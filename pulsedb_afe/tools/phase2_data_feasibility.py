"""Phase-2 DATA FEASIBILITY check for an independent cohort (the AAMI persons). Torch-free, NO model inference.

Uses the original PulseDB files:  Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat  (Subj_Name, Subj_SegIDX)
                                  Segment_Files/PulseDB_Vital/p######.mat              (per-subject raw windows)
and answers: where are the files, which are missing, is the Info->segment mapping valid, are the persons independent
of training and of the 144 Phase-1 persons, how many raw / context-supported / eligible windows exist per person for
three DISTINCT cohorts, and are there enough query windows per person.

Cohorts (never merged):
  A  the AAMI-selected measurements (rows of VitalDB_AAMI_Test_Info.mat; 666 in the Subset)
  B  ALL windows of the AAMI persons with PulseDB's IncludeFlag = 1 (the CSV also gives the count without the flag)
  C  the AAMI_Cal-selected windows (rows of VitalDB_AAMI_Cal_Info.mat; optional)

    python -m pulsedb_afe.tools.phase2_data_feasibility --pulsedb-root /path/to/PulseDB --aami-test-mat ... \
        --train-mat ... --calfree-mat ... --out-dir runs/phase2_feasibility

Phase-1 eligibility rules reproduced: chained +/-4 context windows by T continuity (nL>=1, nR>=1, tolerance 0.05/fs, equal length,
finite T), finite signal in the whole chain, finite SBP/DBP label, and (optionally verified) raw->Cheby2->min-max reconstruction
RMSE <= 1e-3 against the stored PPG_F.
Exit code: 0 = feasible as far as checkable, 2 = at least one blocker (see report), 3 = input error.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..data.subject_mat import SubjectMat
from ..processing.digital_filter import make_bandpass_sos
from ..processing.minmax import minmax
from ..processing.pipeline import PipelineParams, build_context, reconstruct
from .check_subject_overlap import person_id, read_subject_field

INFO_FIELDS = ("Subj_Name", "Subj_SegIDX")
INFO_TEST_REL = "Supplementary_Info_Files/VitalDB_AAMI_Test_Info.mat"
INFO_CAL_REL = "Supplementary_Info_Files/VitalDB_AAMI_Cal_Info.mat"
SEG_REL = "Segment_Files/PulseDB_Vital"
WAVE_RMSE = 1e-3
PHASE1_QUERIES = 50
RESERVED_WINDOWS = 2        # the sweep sets aside a calibration window AND a representative-calibration window; neither is a query


def queries_for(n_eligible: int, max_queries: int = PHASE1_QUERIES) -> int:
    """Queries the sweep (experiments/sweep.py::process_subject) gets from n_eligible windows: e-2 (cal + cal_rep), e-1 if only cal exists."""
    if n_eligible < 2:
        return 0
    return int(min(n_eligible - 1 if n_eligible == 2 else n_eligible - 2, max_queries))


def segment_filename(subj_name: str) -> str:
    return str(subj_name)[:7] + ".mat"              # same rule as pulsedb_v2_make_file_list_FAST.py


# ------------------------------------------------------------------------------------------ readers
def _text(val) -> str:
    if isinstance(val, bytes):
        return val.decode().strip("\x00 ")
    if isinstance(val, str):
        return val.strip("\x00 ")
    a = np.asarray(val)
    if a.dtype.kind in "iu":
        return "".join(chr(int(x)) for x in a.ravel(order="F") if x != 0).strip()
    if a.dtype.kind in "US":
        return "".join(str(x) for x in a.ravel(order="F")).strip()
    if a.dtype.kind == "O" and a.size == 1:
        return _text(a.item())
    raise TypeError(f"cannot decode text of dtype {a.dtype}")


def read_info(path: Path) -> list[tuple[str, int]]:
    """[(Subj_Name, Subj_SegIDX 1-based)] in file order. Only the two fields are decoded."""
    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as hf:
            found = []
            def look(node, level=0):
                if level > 3 or not isinstance(node, h5py.Group):
                    return
                if set(INFO_FIELDS) <= set(node.keys()):
                    found.append(node); return
                for k in node.keys():
                    if k != "#refs#":
                        look(node.get(k), level + 1)
            look(hf)
            if len(found) != 1:
                raise ValueError(f"{path.name}: expected one group with {INFO_FIELDS}, found {len(found)}; top level {list(hf.keys())[:10]}")
            g = found[0]; nd, idd = g[INFO_FIELDS[0]], g[INFO_FIELDS[1]]
            nref, iref = h5py.check_dtype(ref=nd.dtype) is not None, h5py.check_dtype(ref=idd.dtype) is not None
            out = []
            for c1, c2 in zip(nd[()].ravel(order="F"), idd[()].ravel(order="F")):
                name = _text(hf[c1][()] if nref else c1)
                idx = np.asarray(hf[c2][()] if iref else c2).reshape(-1)[0]
                if not np.isfinite(idx) or idx < 1 or idx != int(idx):
                    raise ValueError(f"invalid 1-based Subj_SegIDX {idx!r} for {name}")
                out.append((name, int(idx)))
            return out
    from scipy.io import loadmat, whosmat
    var = [n for n, _, _ in whosmat(path)][0]
    main = np.asarray(loadmat(path, variable_names=[var], struct_as_record=True, squeeze_me=False)[var]).ravel(order="F")
    if not main.dtype.names or not set(INFO_FIELDS) <= set(main.dtype.names):
        raise ValueError(f"{path.name}: first variable {var} lacks {INFO_FIELDS}")
    return [(_text(r["Subj_Name"]), int(np.asarray(r["Subj_SegIDX"]).item())) for r in main]


def read_subset(path: Path, with_ppg: bool = False) -> dict:
    """Subset/Subject, SBP, DBP (and the PPG channel of Signals for HDF5 files)."""
    out = {"subject": read_subject_field(path)}
    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as f:
            g = f["Subset"]
            out["SBP"] = np.asarray(g["SBP"][()], float).ravel(order="F")
            out["DBP"] = np.asarray(g["DBP"][()], float).ravel(order="F")
            if with_ppg:
                out["ppg"] = np.asarray(g["Signals"][:, 1, :], float).T          # h5py order (sample, channel, segment) -> (segment, sample)
    else:
        from scipy.io import loadmat
        s = loadmat(path, struct_as_record=False, squeeze_me=True)["Subset"]
        out["SBP"], out["DBP"] = np.asarray(s.SBP, float).ravel(), np.asarray(s.DBP, float).ravel()
    return out


# ------------------------------------------------------------------------------------------ per-subject scan
def scan_subject(mat, p: PipelineParams) -> dict:
    """Per-window validity, context counts (add_context semantics) and label availability. No filtering, no models."""
    n, dt = mat.n, 1.0 / p.fs; tol = p.tol_factor * dt
    xlen = np.zeros(n, int); tlen = np.zeros(n, int); tfin = np.zeros(n, bool); xfin = np.zeros(n, bool)
    t0 = np.full(n, np.nan); t1 = np.full(n, np.nan)
    sbp = np.full(n, np.nan); dbp = np.full(n, np.nan)
    has_lab = {"SegSBP", "SegDBP"} <= mat.fields
    has_flag = "IncludeFlag" in mat.fields
    flag = np.ones(n, bool)
    for k in range(n):
        x, t = mat.get(k, "PPG_Record"), mat.get(k, "T")
        xlen[k], tlen[k] = len(x), len(t)
        xfin[k] = bool(len(x)) and bool(np.isfinite(x).all()); tfin[k] = bool(len(t)) and bool(np.isfinite(t).all())
        if len(t):
            t0[k], t1[k] = t[0], t[-1]
        if has_flag:
            fl = mat.get(k, "IncludeFlag")
            flag[k] = bool(fl.size) and bool(np.isfinite(fl[0])) and bool(fl[0] > 0)
        if has_lab:
            a, b = mat.get(k, "SegSBP"), mat.get(k, "SegDBP")
            sbp[k] = a[0] if a.size else np.nan; dbp[k] = b[0] if b.size else np.nan
    valid = (xlen == p.win) & (tlen == p.win) & xfin & tfin
    nl = np.zeros(n, int); nr = np.zeros(n, int)
    for i in range(n):
        if not valid[i]:
            continue
        cur = t0[i]
        for off in range(1, p.flank + 1):
            k = i - off
            if k < 0 or tlen[k] != xlen[k] or xlen[k] != xlen[i] or not tfin[k] or abs((cur - t1[k]) - dt) > tol:
                break
            nl[i] += 1; cur = t0[k]
        cur = t1[i]
        for off in range(1, p.flank + 1):
            k = i + off
            if k >= n or tlen[k] != xlen[k] or xlen[k] != xlen[i] or not tfin[k] or abs((t0[k] - cur) - dt) > tol:
                break
            nr[i] += 1; cur = t1[k]
    ctx = valid & (nl >= p.min_left) & (nr >= p.min_right)
    chain_finite = np.zeros(n, bool)
    for i in np.flatnonzero(ctx):
        chain_finite[i] = bool(xfin[i - nl[i]: i + nr[i] + 1].all())
    labels = np.isfinite(sbp) & np.isfinite(dbp)
    return dict(n=n, valid=valid, nl=nl, nr=nr, context=ctx, chain_finite=chain_finite, labels=labels, sbp=sbp, dbp=dbp, has_labels=has_lab, flag=flag, has_flag=has_flag)


def recon_pass(mat, idx: int, p: PipelineParams, sos, thr: float = WAVE_RMSE):
    """Stored-PPG_F reconstruction check for one window: True / False / None (not reconstructable)."""
    ctx = build_context(mat, idx, p)
    if ctx is None:
        return None
    y = reconstruct(ctx[0], ctx[1], sos, p)
    truth = mat.get(idx, "PPG_F")
    if y is None or len(y) != len(truth):
        return None
    return bool(np.sqrt(np.mean((y - truth) ** 2)) <= thr)


def pearson_se(n: int, r: float = 0.6) -> float:
    return float((1 - r * r) / np.sqrt(max(n - 1, 1)))


# ------------------------------------------------------------------------------------------ locating files
def find_files(root: Path | None, extra_dirs: list[Path], explicit_info: Path | None, explicit_cal_info: Path | None,
               seg_dirs: list[Path], persons_files: list[str]):
    info = explicit_info if explicit_info else (root / INFO_TEST_REL if root else None)
    cal = explicit_cal_info if explicit_cal_info else (root / INFO_CAL_REL if root else None)
    dirs = list(seg_dirs) + ([root / SEG_REL] if root else [])
    found, tried = {}, [str(d) for d in dirs]
    for fn in persons_files:
        for d in dirs:
            if (d / fn).is_file():
                found[fn] = d / fn; break
    for sd in extra_dirs:                                   # optional recursive search
        for fn in persons_files:
            if fn not in found:
                hit = next(sd.rglob(fn), None)
                if hit:
                    found[fn] = hit
    return (info if info and Path(info).is_file() else None), (cal if cal and Path(cal).is_file() else None), found, info, cal, tried


# ------------------------------------------------------------------------------------------ main analysis
def run(a) -> dict:
    out = a.out_dir; out.mkdir(parents=True, exist_ok=True)
    root = a.pulsedb_root
    blockers, notes = [], []
    test_sub = read_subset(a.aami_test_mat, with_ppg=not a.no_ppg_compare)
    cal_sub_persons = None
    if a.aami_cal_mat:
        cal_subjects = read_subject_field(a.aami_cal_mat); cal_sub_persons = pd.Series(cal_subjects).map(person_id).value_counts()
    test_persons_subset = pd.Series(test_sub["subject"]).map(person_id)
    # persons: Info is authoritative when available, else the Subset
    persons_subset = sorted(set(test_persons_subset))
    guess_files = [segment_filename(p) for p in persons_subset]
    info_p, cal_info_p, found, info_exp, cal_exp, tried = find_files(root, a.search_dir, a.info_file, a.cal_info_file, a.segments_dir, guess_files)

    # ---- Info file and mapping
    info_rows = read_info(info_p) if info_p else None
    align = {"available": info_rows is not None}
    persons = persons_subset
    if info_rows is not None:
        info_names = [n for n, _ in info_rows]
        persons = sorted({person_id(n) for n in info_names})
        align.update(n_info_rows=len(info_rows), n_subset_rows=len(test_sub["subject"]),
                     persons_info=len(persons), persons_subset=len(persons_subset), same_person_set=persons == persons_subset)
        sub_names = list(test_sub["subject"])
        pos = len(info_names) == len(sub_names) and [person_id(x) for x in info_names] == [person_id(x) for x in sub_names]
        order = sorted(range(len(info_names)), key=lambda i: info_names[i])            # stable sort by name (same rule as the CalFree list script)
        srt = len(info_names) == len(sub_names) and [person_id(info_names[i]) for i in order] == [person_id(x) for x in sub_names]
        align.update(positional=bool(pos), after_stable_sort=bool(srt))
        row_to_info = list(range(len(info_names))) if pos else (order if srt else None)
        align["usable"] = row_to_info is not None
        if row_to_info is None:
            blockers.append("Info rows cannot be aligned with Subset rows (neither positional nor sorted order): labels would be mis-assigned")
    else:
        row_to_info = None
        blockers.append(f"Info file not available: {INFO_TEST_REL}")
    # ---- independence
    train_cache = out / "train_persons.txt"
    if train_cache.exists() and not a.refresh_train_cache:
        train_p = set(train_cache.read_text().split())
    elif a.train_mat:
        train_p = {person_id(x) for x in read_subject_field(a.train_mat)}; train_cache.write_text("\n".join(sorted(train_p)) + "\n")
    elif a.train_ids:
        train_p = {person_id(x) for x in Path(a.train_ids).read_text().split()}
    else:
        raise SystemExit("need --train-mat (or --train-ids / an existing train_persons.txt cache)")
    ph1 = set(); sources = []
    if a.calfree_mat:
        ph1 |= {person_id(x) for x in read_subject_field(a.calfree_mat)}; sources.append("calfree_mat")
    if a.phase1_run:
        f = a.phase1_run / "per_subject_metrics.csv"
        run_p = {person_id(x) for x in pd.read_csv(f, usecols=["subject"]).subject.astype(str)}
        if sources and run_p != ph1:
            notes.append("WARNING: Phase-1 run subjects differ from the CalFree subset persons")
        ph1 |= run_p; sources.append("phase1_run")
    if not ph1:
        raise SystemExit("need --calfree-mat and/or --phase1-run to identify the 144 Phase-1 persons")
    if len(ph1) != 144:
        notes.append(f"WARNING: {len(ph1)} Phase-1 persons found (expected 144)")
    overlap = pd.DataFrame({"person_id": persons})
    names_by_p = {}
    for n in (info_rows and [x for x, _ in info_rows]) or test_sub["subject"]:
        names_by_p.setdefault(person_id(n), n)
    overlap["subj_name"] = overlap.person_id.map(names_by_p)
    overlap["in_info_file"] = overlap.person_id.isin({person_id(n) for n, _ in info_rows}) if info_rows else pd.NA
    overlap["in_aami_test_subset"] = overlap.person_id.isin(persons_subset)
    overlap["n_rows_aami_test_subset"] = overlap.person_id.map(test_persons_subset.value_counts()).fillna(0).astype(int)
    overlap["n_rows_info"] = overlap.person_id.map(pd.Series([person_id(n) for n, _ in info_rows]).value_counts()).fillna(0).astype(int) if info_rows else pd.NA
    if cal_sub_persons is not None:
        overlap["in_aami_cal_subset"] = overlap.person_id.isin(set(cal_sub_persons.index))
        overlap["n_rows_aami_cal_subset"] = overlap.person_id.map(cal_sub_persons).fillna(0).astype(int)
    overlap["in_training"] = overlap.person_id.isin(train_p)
    overlap["in_phase1_144"] = overlap.person_id.isin(ph1)
    overlap["independent"] = ~(overlap.in_training | overlap.in_phase1_144)
    overlap.to_csv(out / "phase2_subject_overlap.csv", index=False)
    if not overlap.independent.all():
        blockers.append(f"{int((~overlap.independent).sum())} persons are NOT independent (training or Phase 1)")
    cal_persons_extra = None
    if cal_sub_persons is not None:
        cal_persons_extra = {"cal_not_in_test": sorted(set(cal_sub_persons.index) - set(persons_subset)),
                             "test_not_in_cal": sorted(set(persons_subset) - set(cal_sub_persons.index))}

    # ---- per-subject files, scan, cohort counts
    cal_rows = read_info(cal_info_p) if cal_info_p else None
    p = PipelineParams(); sos = make_bandpass_sos(p.fs)
    info_by_p, cal_by_p = {}, {}
    for n, i in (info_rows or []):
        info_by_p.setdefault(person_id(n), []).append(i - 1)
    for n, i in (cal_rows or []):
        cal_by_p.setdefault(person_id(n), []).append(i - 1)
    rows, mapping = [], {"checked": 0, "sbp_equal": 0, "dbp_equal": 0, "ppg_equal": 0, "ppg_checked": 0, "ppg_corr_min": 1.0, "index_out_of_range": 0}
    sub_idx_by_p = {}
    for r, nm in enumerate(test_sub["subject"]):
        sub_idx_by_p.setdefault(person_id(nm), []).append(r)
    for pi, pid in enumerate(persons, 1):
        fn = segment_filename(names_by_p[pid])
        rec = {"person_id": pid, "filename": fn, "file_present": fn in found, "file_path": str(found.get(fn, ""))}
        if fn in found:
            with SubjectMat(found[fn], max_cache=64) as mat:
                missing_fields = {"PPG_Record", "T"} - mat.fields
                if missing_fields:
                    rec["error"] = f"missing fields {sorted(missing_fields)}"; rows.append(rec); continue
                s = scan_subject(mat, p)
                elig = s["context"] & s["chain_finite"] & s["labels"]
                rec.update(n_raw_windows=s["n"], n_valid_signal=int(s["valid"].sum()), n_context_supported=int(s["context"].sum()),
                           n_context_finite_chain=int((s["context"] & s["chain_finite"]).sum()), n_label_finite=int(s["labels"].sum()),
                           B_context_label_eligible=int(elig.sum()), labels_in_file=s["has_labels"],
                           includeflag_in_file=s["has_flag"], n_include_flag=int(s["flag"].sum()),
                           B_flagged_context_label_eligible=int((elig & s["flag"]).sum()))
                # recon verification for B (optional, expensive)
                if a.recon == "all":
                    rp = [recon_pass(mat, int(k), p, sos) for k in np.flatnonzero(elig & s["flag"])]
                    rec["B_recon_verified"] = len(rp); rec["B_recon_pass"] = int(sum(x is True for x in rp))
                # cohort A
                a_idx = [k for k in info_by_p.get(pid, [])]
                inr = [k for k in a_idx if 0 <= k < s["n"]]
                mapping["index_out_of_range"] += len(a_idx) - len(inr)
                rec["A_selected"] = len(a_idx); rec["A_index_in_file"] = len(inr)
                rec["A_context_label_eligible"] = int(sum(bool(elig[k]) for k in inr))
                rec["A_context_supported"] = int(sum(bool(s["context"][k]) for k in inr))
                if a.recon in ("selected", "all"):
                    rp = [recon_pass(mat, k, p, sos) for k in inr if elig[k]]
                    rec["A_recon_verified"] = len(rp); rec["A_recon_pass"] = int(sum(x is True for x in rp))
                # mapping verification: Info index -> Subset row (labels, stored PPG)
                if row_to_info is not None and info_rows is not None:
                    info_to_row = {ii: r for r, ii in enumerate(row_to_info)}
                    for ii, (nm, sidx) in enumerate(info_rows):
                        if person_id(nm) != pid or not (0 <= sidx - 1 < s["n"]):
                            continue
                        r = info_to_row.get(ii)
                        if r is None:
                            continue
                        mapping["checked"] += 1
                        if s["has_labels"]:
                            mapping["sbp_equal"] += bool(np.isclose(s["sbp"][sidx - 1], test_sub["SBP"][r], atol=1e-6))
                            mapping["dbp_equal"] += bool(np.isclose(s["dbp"][sidx - 1], test_sub["DBP"][r], atol=1e-6))
                        if "ppg" in test_sub and "PPG_F" in mat.fields:
                            mapping["ppg_checked"] += 1
                            a_, b_ = mat.get(sidx - 1, "PPG_F"), test_sub["ppg"][r]
                            mapping["ppg_equal"] += bool(np.allclose(a_, b_, atol=1e-5))
                            if a_.std() > 0 and b_.std() > 0 and len(a_) == len(b_):
                                mapping["ppg_corr_min"] = min(mapping["ppg_corr_min"], float(np.corrcoef(a_, b_)[0, 1]))
                            else:
                                mapping["ppg_corr_min"] = -1.0
                # cohort C
                if cal_rows is not None:
                    c_idx = [k for k in cal_by_p.get(pid, []) if 0 <= k < s["n"]]
                    rec["C_selected"] = len(cal_by_p.get(pid, [])); rec["C_context_label_eligible"] = int(sum(bool(elig[k]) for k in c_idx))
        rows.append(rec)
        if pi % 10 == 0:
            print(f"[{pi}/{len(persons)}] scanned", flush=True)
    m_ = mapping
    if m_["checked"] and (m_["sbp_equal"] < m_["checked"] or m_["dbp_equal"] < m_["checked"]):
        blockers.append(f"Info mapping NOT validated: SBP/DBP of the Subset rows differ from the per-subject labels in "
                        f"{m_['checked'] - min(m_['sbp_equal'], m_['dbp_equal'])} of {m_['checked']} rows")
    if m_["ppg_checked"] and m_["ppg_equal"] < m_["ppg_checked"]:
        notes.append(f"stored PPG_F equals the Subset PPG in {m_['ppg_equal']} of {m_['ppg_checked']} rows (tolerance 1e-5); minimum correlation {m_['ppg_corr_min']:.6f}")
    el = pd.DataFrame(rows)
    # queries available under the Phase-1 design: 1 calibration window + up to 50 queries
    for c in ("A_context_label_eligible", "B_context_label_eligible", "B_flagged_context_label_eligible", "C_context_label_eligible"):
        if c in el:
            q = el[c].map(lambda v: queries_for(int(v)) if pd.notna(v) else np.nan)
            tag = c.replace("_context_label_eligible", "")
            el[tag + "_queries_available"] = q
            el[tag + "_approx_se_pearson_r0.6"] = [pearson_se(int(x)) if (pd.notna(x) and x > 1) else np.nan for x in q]
    el.to_csv(out / "phase2_subject_eligibility.csv", index=False)

    # ---- missing files
    miss = []
    if not info_p:
        miss.append((INFO_TEST_REL, "REQUIRED", f"searched: {info_exp}", "original PulseDB distribution, folder Supplementary_Info_Files/ (same place as VitalDB_CalFree_Test_Info.mat)"))
    if cal_info_p is None:
        miss.append((INFO_CAL_REL, "OPTIONAL (cohort C only)", f"searched: {cal_exp}", "original PulseDB distribution, folder Supplementary_Info_Files/"))
    absent = [r for r in rows if not r["file_present"]]
    for r in absent:
        miss.append((f"{SEG_REL}/{r['filename']}", "REQUIRED", "searched: " + "; ".join(tried or ["(no segment dir given)"]),
                     "original PulseDB distribution, folder Segment_Files/PulseDB_Vital/ (VitalDB subject files; same source as the 144 CalFree subject files)"))
    if absent:
        blockers.append(f"{len(absent)} of {len(rows)} per-subject files missing")
    with open(out / "phase2_missing_files.txt", "w") as f:
        f.write(f"# Phase-2 data feasibility: missing files ({len(miss)} entries). Expected name | status | where searched | where to obtain\n")
        for m in miss:
            f.write(" | ".join(m) + "\n")
        if not miss:
            f.write("(none)\n")
    if absent:
        (out / "phase2_download_filenames.txt").write_text("\n".join(sorted({r["filename"] for r in absent})) + "\n")

    summary = dict(persons=len(persons), files_present=int(el.file_present.sum()) if len(el) else 0, alignment=align,
                   mapping_verification=mapping, n_independent=int(overlap.independent.sum()), n_in_training=int(overlap.in_training.sum()),
                   n_in_phase1=int(overlap.in_phase1_144.sum()), phase1_sources=sources, cal_persons=cal_persons_extra,
                   blockers=blockers, notes=notes, recon_mode=a.recon)
    (out / "phase2_feasibility.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "phase2_data_feasibility_report.md").write_text(report(summary, overlap, el, miss, tried, info_exp, cal_rows is not None))
    return summary


# ------------------------------------------------------------------------------------------ report
def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        L.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(L)


def cohort_table(el: pd.DataFrame, col: str, label: str):
    if col not in el or not len(el):
        return None
    x = el[col].dropna().astype(int)
    if not len(x):
        return None
    q = x.map(queries_for)
    return {"cohort": label, "persons_with_data": int(len(x)), "total_eligible_windows": int(x.sum()), "min": int(x.min()),
            "median": float(x.median()), "max": int(x.max()), "persons >= 52 (cal + cal_rep + 50 queries)": int((x >= PHASE1_QUERIES + RESERVED_WINDOWS).sum()),
            "persons >= 21": int((x >= 21).sum()), "persons >= 11": int((x >= 11).sum()), "persons <= 5": int((x <= 5).sum()),
            "median queries": float(q.median()), "approx SE of r at r=0.6 (median)": pearson_se(int(q.median())) if q.median() > 1 else float("nan")}


def report(s: dict, overlap: pd.DataFrame, el: pd.DataFrame, miss, tried, info_exp, have_cal: bool) -> str:
    L = ["# Phase-2 data feasibility report", "",
         "Scope: data feasibility only. No model inference, no change of acceptance limits or sample-size rule, no Phase-2 protocol freeze.", "",
         "## 1. Verdict", ""]
    if s["blockers"]:
        L += ["**NOT FEASIBLE YET** - blockers:"] + [f"- {b}" for b in s["blockers"]]
    else:
        L += ["No blocker found by this check (see sections 3-6 for the numbers)."]
    L += ["", "## 2. Files", "", f"- Persons (AAMI): {s['persons']}", f"- Per-subject files present: {s['files_present']} / {s['persons']}",
          f"- Info file: {'found' if s['alignment']['available'] else 'MISSING (expected ' + str(info_exp) + ')'}",
          f"- Segment folders searched: {', '.join(tried) if tried else '(none given)'}", "- Full list of missing files: phase2_missing_files.txt", ""]
    L += ["## 3. Info -> Subset -> segment mapping", ""]
    a = s["alignment"]
    if a["available"]:
        L += [f"- Info rows {a['n_info_rows']}, Subset rows {a['n_subset_rows']}; persons Info {a['persons_info']} / Subset {a['persons_subset']}; same person set: {a['same_person_set']}",
              f"- Row alignment: positional = {a['positional']}, after stable sort by name = {a['after_stable_sort']} -> usable = {a['usable']}"]
        m = s["mapping_verification"]
        if m["checked"]:
            L += [f"- Mapping check on {m['checked']} Info rows: SBP identical {m['sbp_equal']}, DBP identical {m['dbp_equal']}, stored PPG_F identical {m['ppg_equal']} of {m['ppg_checked']} compared (min correlation {m['ppg_corr_min']:.6f})",
                  "  (a correct Info mapping gives all rows identical; any shortfall invalidates the mapping)"]
        else:
            L += ["- Mapping check could not be run (per-subject files missing)."]
        if m["index_out_of_range"]:
            L += [f"- WARNING: {m['index_out_of_range']} Info indices fall outside the person's file"]
    else:
        L += ["- Not checkable: Info file missing. (Waveform matching is deliberately NOT implemented while the Info file is obtainable.)"]
    L += ["", "## 4. Person-level independence", "", f"- Persons checked: {len(overlap)}; in training: {s['n_in_training']}; in the 144 Phase-1 persons: {s['n_in_phase1']}; independent: {s['n_independent']}",
          f"- Phase-1 persons taken from: {', '.join(s['phase1_sources'])}", "- Per-person flags: phase2_subject_overlap.csv"]
    if s.get("cal_persons"):
        c = s["cal_persons"]; L += [f"- AAMI_Cal persons not in AAMI_Test: {len(c['cal_not_in_test'])}; AAMI_Test persons not in AAMI_Cal: {len(c['test_not_in_cal'])}"]
    for n in s["notes"]:
        L += [f"- {n}"]
    L += ["", "## 5. Windows per person - three DISTINCT cohorts", "",
          "A = the AAMI-selected measurements (Info rows). B = ALL original windows of these persons that PulseDB marks as included (IncludeFlag = 1; the unflagged count is in the CSV). C = AAMI_Cal-selected windows (needs the Cal Info file).",
          "Eligible = valid signal, chained context nL>=1 and nR>=1 (+/-4, T-continuity), finite signal in the chain, finite SBP/DBP label"
          + (" (reconstruction RMSE check: " + s["recon_mode"] + ")" if s["recon_mode"] != "none" else " (reconstruction check not run)") + ".", ""]
    tabs = [cohort_table(el, "A_context_label_eligible", "A selected (666)"), cohort_table(el, "B_flagged_context_label_eligible", "B all PulseDB-included windows (IncludeFlag=1)"),
            cohort_table(el, "C_context_label_eligible", "C AAMI_Cal-selected")]
    tabs = [t for t in tabs if t]
    if tabs:
        L += [_md(pd.DataFrame(tabs)), ""]
        if len(el) and "B_recon_pass" in el:
            L += [f"Reconstruction verified for all B candidates: pass {int(el.B_recon_pass.sum())} of {int(el.B_recon_verified.sum())}.", ""]
        if "A_recon_pass" in el:
            L += [f"Reconstruction verified for cohort A: pass {int(el.A_recon_pass.sum())} of {int(el.A_recon_verified.sum())}.", ""]
        L += ["## 6. Are there enough queries for within-subject Pearson and prediction spread?", "",
              f"Phase 1 used {PHASE1_QUERIES} queries per person (all 144 persons had {PHASE1_QUERIES}). The sweep sets aside a calibration window and a representative-calibration window that are not queries, so {PHASE1_QUERIES} queries need >= {PHASE1_QUERIES + RESERVED_WINDOWS} eligible windows; the columns above count persons that reach the same design.",
              "The last column is the approximate standard error of a within-subject Pearson r of 0.6 estimated from the median number of queries; it is descriptive, not a threshold.", ""]
        for t in tabs:
            L += [f"- {t['cohort']}: {t['persons >= 52 (cal + cal_rep + 50 queries)']} of {t['persons_with_data']} persons reach the Phase-1 design (>= 52 eligible windows); median {t['median queries']:.0f} queries; approx SE(r) {t['approx SE of r at r=0.6 (median)']:.2f}"]
    else:
        L += ["Per-subject files are missing, so no window counts can be given.", ""]
    L += ["", "## 7. Missing source files", ""] + (["- " + " | ".join(m) for m in miss] if miss else ["(none)"])
    L += ["", "Outputs: phase2_subject_overlap.csv, phase2_subject_eligibility.csv, phase2_missing_files.txt, phase2_feasibility.json"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pulsedb-root", type=Path, help="root of the ORIGINAL PulseDB distribution (contains Supplementary_Info_Files/ and Segment_Files/)")
    ap.add_argument("--info-file", type=Path, help="override VitalDB_AAMI_Test_Info.mat")
    ap.add_argument("--cal-info-file", type=Path, help="override VitalDB_AAMI_Cal_Info.mat (optional, cohort C)")
    ap.add_argument("--segments-dir", type=Path, action="append", default=[], help="folder with p######.mat (repeatable)")
    ap.add_argument("--search-dir", type=Path, action="append", default=[], help="recursively search this folder for missing subject files")
    ap.add_argument("--aami-test-mat", type=Path, required=True)
    ap.add_argument("--aami-cal-mat", type=Path)
    ap.add_argument("--train-mat", type=Path); ap.add_argument("--train-ids", type=Path)
    ap.add_argument("--refresh-train-cache", action="store_true")
    ap.add_argument("--calfree-mat", type=Path); ap.add_argument("--phase1-run", type=Path)
    ap.add_argument("--recon", choices=("none", "selected", "all"), default="selected",
                    help="reconstruction RMSE check: none | selected (cohort A, default) | all (every eligible window of cohort B; slow)")
    ap.add_argument("--no-ppg-compare", action="store_true", help="skip reading Subset/Signals for the stored-PPG comparison")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/phase2_feasibility"))
    a = ap.parse_args(argv)
    if (a.out_dir / "phase2_data_feasibility_report.md").exists():
        print(f"{a.out_dir} already holds a feasibility report; use a new --out-dir (results are not overwritten)."); return 3
    try:
        s = run(a)
    except SystemExit:
        raise
    except Exception as e:                                           # noqa: BLE001
        print(f"INPUT ERROR: {type(e).__name__}: {e}"); return 3
    print((a.out_dir / "phase2_data_feasibility_report.md").read_text())
    return 2 if s["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
