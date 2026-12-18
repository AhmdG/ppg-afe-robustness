"""E1 / E2 / E3 sweep runner (spec v1.0): clean reference + one-parameter-at-a-time AFE sweeps,
calibration-free and one-point-calibrated predictions in ONE pass.

Per subject:
  * qualifying segments = the Delivery-A eligible set, ordered by T[0];
  * earliest qualifying segment = calibration observation, the rest = queries (capped);
  * SubjectReference (locked scaling) from the subject's CLEAN raw windows;
  * for every condition/realization: degrade the WHOLE raw context -> frozen digital chain ->
    minmax -> frozen SBP/DBP models. Calibration and query see the SAME theta (spec).
Raw predictions are written; metrics are derived later (analysis/summarize.py), so the
calibration offset b = y_cal - yhat_cal(theta) is computed from this theta's own cal prediction.
Nothing is cached across conditions (spec 2.3: recompute on demand).
"""
from __future__ import annotations
import argparse, datetime as dt, json, os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import __version__
from ..afe.noise import reference_ac_rms
from ..afe.reference import SubjectReference
from ..models.identity import expected_hashes, verify_hashes
from ..processing.digital_filter import make_bandpass_sos
from ..provenance import build_manifest, diff_settings, effective_settings, sha256_file, subject_seed_id, write_json
from ..processing.pipeline import PipelineParams, build_context, reconstruct
from .design import Condition, build_conditions, make_afe, select_queries

COLS = ["cid", "param", "level", "rep", "subject", "segment_index", "role", "t0",
        "SBP_true", "DBP_true", "SBP_hat", "DBP_hat"]


def subject_id(name: str, mode: str = "legacy_masked") -> int:
    """Noise-seed subject component. Default = the convention of every run made before v0.4.0;
    mode='spec_literal' follows the Specification v2.0 text (see provenance.subject_seed_id)."""
    return subject_seed_id(name, mode)


REF_COLS = ["subject", "n_windows", "mean_level", "ac_rms_broadband", "ac_rms_inband", "ac_peak", "q_lo", "q_hi"]


def reference_row(name, ref: SubjectReference, windows, sos) -> dict:
    """Per-subject locked-reference summary incl. the 0.5-8 Hz (digital band) AC RMS used for in-band SNR reporting."""
    return {"subject": name, "n_windows": ref.n_windows, "mean_level": ref.mean_level,
            "ac_rms_broadband": ref.ac_rms, "ac_rms_inband": reference_ac_rms(windows, sos),
            "ac_peak": ref.ac_peak, "q_lo": ref.q_lo, "q_hi": ref.q_hi}


def process_subject(mat, subj_name, items, conditions, predictors, params, sos, study, ref_sink=None):
    """items: list of dict(idx, SBP_true, DBP_true) for the subject's qualifying segments.
    predictors: {'SBP': fn, 'DBP': fn}, fn((N,1250) float32) -> (N,) mmHg.
    Returns (rows, stats)."""
    stats = Counter()
    cal_cfg = study["calibration"]
    for it in items:
        it["t0"] = float(mat.get(it["idx"], "T")[0])
    items = sorted(items, key=lambda d: d["t0"])
    # S6 (spec v2.0): optionally drop subjects with fewer eligible segments than a floor (0 = Phase-1 behaviour)
    floor = int((study.get("eligibility") or {}).get("min_eligible_segments_per_subject", 0) or 0)
    if floor and len(items) < floor:
        stats["subject_below_min_eligible"] += 1
        return [], stats
    min_q = int(cal_cfg["min_query_segments"])
    if len(items) < 1 + min_q:
        stats["subject_too_few_segments"] += 1
        return [], stats

    # locked reference from ALL the subject's clean qualifying windows (labels never used)
    ref = SubjectReference.from_windows(
        [mat.get(it["idx"], "PPG_Record") for it in items],
        study["afe"]["ref_peak_pct"], tuple(study["afe"]["ref_range_pct"]))
    if ref_sink is not None:
        ref_sink.append(reference_row(subj_name, ref, [mat.get(it["idx"], "PPG_Record") for it in items], sos))

    cal, pool = items[0], items[1:]
    # Secondary, ORACLE-style calibration candidate (uses the subject's other labels, so it is an
    # upper bound, never the spec's primary result): the segment whose labels are closest to the
    # subject's median. Excluded from the queries so cal / cal_rep are scored on the same queries.
    alt = None
    if cal_cfg.get("representative_calibration", True) and len(pool) > min_q:
        med_s = np.median([d["SBP_true"] for d in pool]); med_d = np.median([d["DBP_true"] for d in pool])
        j = int(np.argmin([abs(d["SBP_true"] - med_s) + abs(d["DBP_true"] - med_d) for d in pool]))
        alt = pool.pop(j)
    queries = pool
    keep = select_queries(len(queries), int(cal_cfg["max_query_segments_per_subject"]),
                          cal_cfg["query_selection"])
    chosen = [("cal", cal)] + ([("cal_rep", alt)] if alt is not None else []) + \
             [("query", queries[i]) for i in keep]

    segs = []
    for role, it in chosen:
        built = build_context(mat, it["idx"], params)
        if built is None:
            stats["context_below_min"] += 1
            if role == "cal":                       # no calibration observation -> subject unusable
                stats["subject_no_cal"] += 1
                return [], stats
            continue                                # cal_rep / query dropped (counted above)
        ctx, sl, _, _ = built
        segs.append((role, it, ctx, sl, ctx[sl]))

    sid = subject_id(subj_name, study["afe"].get("seed_mode", "legacy_masked"))
    seg_noise = study["afe"]["noise_reference"] == "segment"
    rows = []
    for cond in conditions:
        for rep in range(cond.n_reps):
            afe_shared = None if (cond.param == "snr_db" and seg_noise) else \
                make_afe(cond, ref, params.fs, study, rep)
            recons, ok = [], []
            for role, it, ctx, sl, raw_c in segs:
                afe = afe_shared or make_afe(cond, ref, params.fs, study, rep, segment_window=raw_c)
                r = reconstruct(ctx, sl, sos, params, afe=afe, seed_key=(sid, it["idx"]))
                ok.append(r is not None)
                if r is not None:
                    recons.append(r.astype(np.float32))
                else:
                    stats[f"failed_window[{cond.cid}]"] += 1
            preds = {t: np.full(len(segs), np.nan) for t in ("SBP", "DBP")}
            if recons:
                arr = np.stack(recons)
                pos = np.flatnonzero(ok)
                for t in ("SBP", "DBP"):
                    preds[t][pos] = np.asarray(predictors[t](arr), dtype=np.float64)
            for k, (role, it, _, _, _) in enumerate(segs):
                rows.append((cond.cid, cond.param, np.nan if cond.level is None else cond.level, rep,
                             subj_name, it["idx"], role, it["t0"], it["SBP_true"], it["DBP_true"],
                             preds["SBP"][k], preds["DBP"][k]))
    return rows, stats


def load_eligible_items(root: Path, ds: dict, pp: dict, outputs: Path | None = None):
    """Torch-free: {file: (subject_name, items)} for the Delivery-A eligible set with finite labels,
    plus a Counter of dropped rows. Shared by the sweep and by `sensitivity preview-s6`."""
    from .reference_validation import build_eligible
    eligible, _ = build_eligible(root / ds["manifest_csv"], root / ds["verification_csv"],
                                 float(pp["wave_rmse_threshold"]))
    e0 = pd.read_csv((outputs or root / ds["outputs_dir"]) / "e0_predictions.csv").set_index("record_index")
    drop, out = Counter(), {}
    for fname in sorted(eligible.subject_filename.unique()):
        recs = eligible[eligible.subject_filename.eq(fname)]
        items = []
        for r in recs.itertuples(index=False):
            row = int(r.subset_row_0based)
            if row not in e0.index:
                drop["missing_in_e0"] += 1; continue
            sbp, dbp = float(e0.loc[row, "SBP_true"]), float(e0.loc[row, "DBP_true"])
            if not (np.isfinite(sbp) and np.isfinite(dbp)):
                drop["nonfinite_label"] += 1; continue
            items.append({"idx": int(r.segment_index_python_0based), "SBP_true": sbp, "DBP_true": dbp})
        out[fname] = (str(recs.Subj_Name.iloc[0]), items)
    return out, drop


def _resume_guard(out_dir: Path, study_path: Path, study: dict, resume: bool):
    """--resume must not silently mix settings (v0.3.x skipped finished subjects by name only)."""
    man = out_dir / "run_manifest.json"
    if not resume:
        return
    if man.exists():
        old = json.loads(man.read_text())
        d = diff_settings(yaml.safe_load(old["study_yaml"]), study)
        if d:
            raise SystemExit("refusing --resume: executable settings differ from the run manifest: "
                             + json.dumps({k: list(v) for k, v in d.items()}, default=str)
                             + " -> use a NEW --out-dir")
    elif (out_dir / "predictions.csv").exists():
        print("WARNING: --resume on a directory without run_manifest.json (pre-v0.4.0 run): "
              "settings cannot be verified; prefer a new --out-dir.", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="E1/E2/E3 sweeps (spec v2.0, package %s)" % __version__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "study.yaml")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "reference.yaml")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/sweep"))
    ap.add_argument("--max-subjects", type=int, default=0)
    ap.add_argument("--only", type=str, default="", help="comma list of params, e.g. lpf_hz,snr_db (clean always runs)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-hash-mismatch", action="store_true",
                    help="do NOT abort when a checkpoint SHA256 differs from Specification v2.0 (documented deviation only)")
    a = ap.parse_args(argv)

    study, cfg = yaml.safe_load(open(a.study)), yaml.safe_load(open(a.config))
    ds, pp, cx, rt = cfg["dataset"], cfg["preprocessing"], cfg["context"], cfg["runtime"]
    root = Path(a.data_dir or os.environ.get("PULSEDB_DIR") or ds.get("data_dir") or ".")
    eff = effective_settings(study)

    import torch  # noqa: F401  (kept local: package stays importable without torch)
    from ..models.checkpoint_loader import load_frozen, sha256
    from ..models.predict import predict
    from ..models.runtime import configure_runtime, resolve_device
    from ..data.subject_mat import SubjectMat

    configure_runtime(rt["seed"], rt["num_cpu_threads"])
    device, batch = resolve_device(rt["device"]), int(rt["batch_size"])
    outputs = root / ds["outputs_dir"]
    models, fps = {}, {}
    for t in ("SBP", "DBP"):
        ck = outputs / f"pulsedb_ppgonly_resnet18_{t.lower()}.pt"
        fps[t] = sha256(ck)                                   # hash BEFORE loading / predicting anything
    exp = expected_hashes(cfg)
    identity = verify_hashes(fps, exp, enforce=not a.allow_hash_mismatch)
    for t in ("SBP", "DBP"):
        models[t] = load_frozen(t, outputs / f"pulsedb_ppgonly_resnet18_{t.lower()}.pt", device)
    predictors = {t: (lambda arr, m=models[t]: predict(m, arr, batch, device)) for t in models}

    params = PipelineParams(fs=pp["fs"], win=pp["segment_length"], flank=cx["segments_per_side"],
                            tol_factor=cx["timestamp_tol_factor"], min_left=cx["require_nl_ge"],
                            min_right=cx["require_nr_ge"], minmax_eps=pp["minmax_degenerate_threshold"])
    flt = pp["filter"]
    sos = make_bandpass_sos(pp["fs"], flt["order"], flt["stopband_db"], flt["band_hz"])
    only = tuple(s for s in a.only.split(",") if s) or None
    conditions = build_conditions(study, only)

    by_file, drop = load_eligible_items(root, ds, pp, outputs)
    files = sorted(by_file)
    if a.max_subjects:
        files = files[:a.max_subjects]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    _resume_guard(a.out_dir, a.study, study, a.resume)
    out_csv = a.out_dir / "predictions.csv"
    ref_csv, status_csv = a.out_dir / "subject_reference.csv", a.out_dir / "subject_status.csv"
    done = set()
    if a.resume and out_csv.exists():
        done = set(pd.read_csv(out_csv, usecols=["subject"]).subject.unique())
    else:
        for f in (out_csv, ref_csv, status_csv):
            if f.exists():
                f.unlink()

    manifest = build_manifest(
        argv=argv, study_path=a.study, study=study, config_path=a.config, cfg=cfg, data_root=root,
        fingerprints=fps, expected_hashes=exp,
        subjects_selected=[by_file[f][0] for f in files],
        extra={"conditions": [c.cid for c in conditions], "only": list(only) if only else None,
               "model_identity": identity, "device": str(device), "resume": bool(a.resume),
               "hash_mismatch_allowed": bool(a.allow_hash_mismatch),
               "seed_mode_note": ("legacy_masked = crc32 & 0x7FFFFFFF (all runs before v0.4.0); "
                                  "spec_literal = crc32 as written in Specification v2.0")})
    write_json(a.out_dir / "run_manifest.json", manifest)

    total, n_subj = Counter(drop), 0
    for fi, fname in enumerate(files, 1):
        name, items = by_file[fname]
        if name in done:
            continue
        ref_rows = []
        with SubjectMat(root / ds["segments_dir"] / fname, max_cache=256) as mat:
            rows, st = process_subject(mat, name, [dict(x) for x in items], conditions, predictors, params, sos,
                                       study, ref_sink=ref_rows)
        total.update(st)
        status = ("written" if rows else
                  "below_min_eligible" if st.get("subject_below_min_eligible") else
                  "no_calibration_segment" if st.get("subject_no_cal") else "too_few_segments")
        pd.DataFrame([{"subject": name, "n_eligible_segments": len(items), "status": status}]).to_csv(
            status_csv, mode="a", header=not status_csv.exists(), index=False)
        if rows:
            pd.DataFrame(rows, columns=COLS).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            pd.DataFrame(ref_rows, columns=REF_COLS).to_csv(ref_csv, mode="a", header=not ref_csv.exists(), index=False)
            n_subj += 1
        print(f"[{fi}/{len(files)}] {name}: {len(rows)} rows", flush=True)

    meta = {"fingerprints": fps, "n_conditions": len(conditions), "subjects_written": n_subj,
            "device": str(device), "study": study, "stats": dict(total), "package_version": __version__,
            "seed_mode": eff["afe"]["seed_mode"]}
    (a.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    manifest.update({"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "subjects_written_this_invocation": n_subj, "stats": dict(total),
                     "predictions_csv_sha256": sha256_file(out_csv) if out_csv.exists() else None})
    write_json(a.out_dir / "run_manifest.json", manifest)
    print(json.dumps({k: meta[k] for k in ("n_conditions", "subjects_written", "stats")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
