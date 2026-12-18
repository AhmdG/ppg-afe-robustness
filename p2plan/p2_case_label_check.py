#!/usr/bin/env python3
"""P2-PLAN-01 reconciliation checks for D2 (IncludeFlag), D4 (label fields) and D12 (multi-case).
Two modes, both restricted to data that are NOT part of the untouched cohort:
  pilots : the five previously inspected pilots. Reads CaseID, T, WinSeqID, IncludeFlag and the label fields only to
           count finite values (no label value is stored, printed or used for anything else).
  phase1 : the archived Phase-1 persons (Delivery-A eligible windows via build_eligible). Reads CaseID, T, IncludeFlag.
Outputs go to a new unique directory (mode 'x'). No model, no AFE, no predictions."""
import argparse, collections, datetime as dt, importlib, json, os, secrets, sys
sys.dont_write_bytecode = True
import numpy as np

def decode(a):
    v = [float(x) for x in a]
    if v and all(x.is_integer() and 32 <= x < 127 for x in v):
        return "".join(chr(int(x)) for x in v)
    return str(v[0]) if len(v) == 1 else str(v)

def case_table(mat, idxs):
    rows = collections.defaultdict(lambda: {"n": 0, "t_min": np.inf, "t_max": -np.inf, "seq_min": np.inf, "seq_max": -np.inf})
    for i in idxs:
        c = decode(mat.get(i, "CaseID")); t = mat.get(i, "T"); r = rows[c]
        r["n"] += 1; r["t_min"] = min(r["t_min"], float(t[0])); r["t_max"] = max(r["t_max"], float(t[-1]))
        if "WinSeqID" in mat.fields:
            s = float(mat.get(i, "WinSeqID")[0]); r["seq_min"] = min(r["seq_min"], s); r["seq_max"] = max(r["seq_max"], s)
    cases = sorted(rows.items(), key=lambda kv: kv[1]["t_min"])
    disjoint = all(cases[j][1]["t_max"] < cases[j + 1][1]["t_min"] for j in range(len(cases) - 1))
    seq_ok = ("WinSeqID" not in mat.fields) or all(cases[j][1]["seq_max"] < cases[j + 1][1]["seq_min"] for j in range(len(cases) - 1))
    return {"n_cases": len(cases), "cases_by_T": [{"case": c, **r} for c, r in cases],
            "T_ranges_disjoint": bool(disjoint), "WinSeqID_consistent_with_T_order": bool(seq_ok),
            "case_order_determinable": bool(disjoint and seq_ok) or len(cases) <= 1}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilots", "phase1", "dir"], required=True)
    ap.add_argument("--pkg-root", required=True); ap.add_argument("--out-root", required=True)
    ap.add_argument("--pilot-dir"); ap.add_argument("--pilot-ids", default=None)
    ap.add_argument("--config"); ap.add_argument("--data-dir")
    ap.add_argument("--segments-dir", help="override the segment-file directory (phase1 mode) or the directory to scan (dir mode)")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    pkg = os.path.abspath(a.pkg_root); sys.path.insert(0, os.path.dirname(pkg)); name = os.path.basename(pkg)
    SubjectMat = importlib.import_module(f"{name}.data.subject_mat").SubjectMat
    out = os.path.join(a.out_root, f"p2_case_label_check_{a.mode}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False); res = []
    if a.mode == "pilots":
        if not a.pilot_ids: ap.error("--pilot-ids is required for pilots")
        for pid in [x.strip() for x in a.pilot_ids.split(",") if x.strip()]:
            r = {"pilot": pid}
            try:
                with SubjectMat(os.path.join(a.pilot_dir, pid + ".mat"), max_cache=8) as m:
                    r.update(case_table(m, range(m.n)))
                    fl = np.array([float(m.get(i, "IncludeFlag")[0]) for i in range(m.n)])
                    r["IncludeFlag"] = {"n": int(fl.size), "n_gt0": int((fl > 0).sum()), "n_nonfinite": int((~np.isfinite(fl)).sum())}
                    for f in ("SegSBP", "SegDBP"):
                        sizes = collections.Counter(m.get(i, f).size for i in range(m.n))
                        fin = sum(int(np.isfinite(m.get(i, f)).all()) for i in range(m.n))
                        r[f] = {"elements_per_window": dict(sizes), "windows_finite": fin, "windows": m.n}
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"
            res.append(r)
    elif a.mode == "dir":
        files = sorted(f for f in os.listdir(a.segments_dir) if f.endswith(".mat"))
        files = files[:a.max_files] if a.max_files else files
        for fname in files:
            r = {"file": fname}
            try:
                with SubjectMat(os.path.join(a.segments_dir, fname), max_cache=8) as m:
                    r.update(case_table(m, range(m.n)))
                    flag = [float(m.get(i, "IncludeFlag")[0]) for i in range(m.n)]
                    cid_ = [decode(m.get(i, "CaseID")) for i in range(m.n)]
                    r["n_windows_in_file"] = m.n; r["n_flagged"] = int(sum(f > 0 for f in flag))
                    r["flagged_by_case"] = {c: int(sum(1 for ci, f in zip(cid_, flag) if ci == c and f > 0)) for c in set(cid_)}
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"
            res.append(r)
    else:
        import yaml
        from pulsedb_afe.experiments.reference_validation import build_eligible
        cfg = yaml.safe_load(open(a.config)); ds, pp = cfg["dataset"], cfg["preprocessing"]
        root = a.data_dir
        el, _ = build_eligible(os.path.join(root, ds["manifest_csv"]), os.path.join(root, ds["verification_csv"]), float(pp["wave_rmse_threshold"]))
        seg = a.segments_dir or os.path.join(root, ds["segments_dir"])
        for fname in sorted(el.subject_filename.unique()):
            idx = sorted(int(i) for i in el[el.subject_filename.eq(fname)].segment_index_python_0based)
            r = {"file": fname, "n_eligible": len(idx)}
            with SubjectMat(os.path.join(seg, fname), max_cache=8) as m:
                r.update(case_table(m, idx))
                fl_el = np.array([float(m.get(i, "IncludeFlag")[0]) for i in idx])
                fl_all = np.array([float(m.get(i, "IncludeFlag")[0]) for i in range(m.n)])
                r["n_windows_in_file"] = m.n; r["eligible_with_IncludeFlag_gt0"] = int((fl_el > 0).sum())
                r["file_windows_with_IncludeFlag_gt0"] = int((fl_all > 0).sum())
                first = r["cases_by_T"][0]["n"] if r["cases_by_T"] else 0
                r["n_eligible_earliest_case"] = first
            res.append(r)
    summ = {"n": len(res)}
    if a.mode == "dir":
        ok = [r for r in res if "error" not in r]
        summ.update(files_read=len(ok), files_with_error=len(res) - len(ok),
                    multi_case=sum(r["n_cases"] > 1 for r in ok),
                    multi_case_order_not_determinable=sum(r["n_cases"] > 1 and not r["case_order_determinable"] for r in ok),
                    windows=sum(r["n_windows_in_file"] for r in ok), flagged_windows=sum(r["n_flagged"] for r in ok),
                    files_with_unflagged_windows=sum(r["n_flagged"] < r["n_windows_in_file"] for r in ok),
                    files_ge52_flagged_pooled=sum(r["n_flagged"] >= 52 for r in ok),
                    files_single_case_ge52_flagged=sum(r["n_cases"] == 1 and r["n_flagged"] >= 52 for r in ok),
                    multi_case_any_case_ge52=sum(r["n_cases"] > 1 and max(r["flagged_by_case"].values()) >= 52 for r in ok))
    if a.mode == "phase1":
        summ.update(persons_multi_case=sum(r["n_cases"] > 1 for r in res),
                    persons_order_not_determinable=sum(not r["case_order_determinable"] for r in res),
                    persons_ge52_pooled=sum(r["n_eligible"] >= 52 for r in res),
                    persons_ge52_earliest_case=sum(r["n_eligible_earliest_case"] >= 52 for r in res),
                    eligible_windows=sum(r["n_eligible"] for r in res),
                    eligible_with_IncludeFlag_gt0=sum(r["eligible_with_IncludeFlag_gt0"] for r in res),
                    file_windows=sum(r["n_windows_in_file"] for r in res),
                    file_windows_IncludeFlag_gt0=sum(r["file_windows_with_IncludeFlag_gt0"] for r in res))
    with open(os.path.join(out, "p2_case_label_check.json"), "x") as f:
        json.dump({"summary": summ, "records": res}, f, indent=2, default=str)
    print(json.dumps(summ, indent=2)); print("Output:", out)

if __name__ == "__main__":
    main()
