#!/usr/bin/env python3
"""P3AR-ANALYSIS-01 v1.0: exploratory analysis of the assembled Phase-3 Stage-3A-R predictions (re-centred combinations).

Frozen with the F3A-R note BEFORE any Stage-3A-R prediction exists; the assembled folder must list this file's SHA-256
among its runner files. Same read-outs as P3A-ANALYSIS-01 v1.0 (c28f0f43...): package metrics unchanged, B = 2,000,
seed 20261014, singles, pairs with interaction, ladder, cf primary and cal descriptive, intervals only. Added
(Specification v3.1, protocol s.4): for each of the 21 re-centred conditions and both targets and modes, the failed-window
share and subjects in Stage 3A and 3A-R, and the paired change dMAE(3A-R) - dMAE(3A) over subjects present in both,
bootstrapped with the same weights (metrics._boot on [dMAE_3A, dMAE_3AR] per subject). Reads only the verified Stage-3A-R
assembled folder, the locked Stage-3A analysis folder and the protocol; opens no recording; writes a new folder.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib
import io
import json
import os
import secrets
import types

VERSION = "p3ar_analyze/1.0"
PINS = {
    "metrics": "afcb65c67d383644a8685ef9e4c7e14873e7bd56d4a3f9d86d4060d23414eba8",
    "protocol": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "p2_screen_v1_1.py": "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657",
    "selected_cohort_p2": "fbc45cacbcbc8df32d307f55d1bf1b82e73e0335c037b5c3742c538fcfd4c90b",
    "p3a_analysis_manifest": "1319041caaec48ce1672f87e6e9b1dab7b4c85fe1c39daafa3bb91073f4c8950",
}
N_COHORT = 458
TARGETS = ("SBP", "DBP")
MODES = ("cf", "cal")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_pinned(path, name, want):
    src = open(path, "rb").read()
    if hashlib.sha256(src).hexdigest() != want:
        raise SystemExit(f"REFUSED: {os.path.basename(path)} differs from its pinned SHA-256")
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def _row(macro, cid, mode, t):
    r = macro[(macro.cid == cid) & (macro["mode"] == mode) & (macro.target == t)]
    if len(r) != 1:
        raise SystemExit(f"REFUSED: {t} {cid} {mode} not found exactly once")
    return r.iloc[0]


def cell(macro, cid, mode, t):
    r, c = _row(macro, cid, mode, t), _row(macro, "clean", mode, t)
    return {"delta_mae": float(r.delta_mae), "delta_lo": float(r.delta_lo), "delta_hi": float(r.delta_hi),
            "delta_centered": float(r.delta_centered), "dcentered_lo": float(r.dcentered_lo), "dcentered_hi": float(r.dcentered_hi),
            "delta_pearson": float(r.delta_pearson), "dpearson_lo": float(r.dpearson_lo), "dpearson_hi": float(r.dpearson_hi),
            "delta_bias_point": float(r.bias - c.bias), "delta_pred_std_point": float(r.pred_std - c.pred_std),
            "mae_clean": float(c.mae), "n_subjects": int(r.n_subjects)}


def interaction(M, ps, a, b, ab, mode, t, B, seed):
    import numpy as np
    sub = ps[(ps["mode"] == mode) & (ps.target == t)]
    piv = sub.pivot(index="subject", columns="cid", values="mae")
    X = np.column_stack([piv[a] + piv[b] - piv["clean"], piv[ab]]).astype(float)
    _, ci_d, _, pt_d = M._boot(X, 0, B, seed)
    return {"interaction": float(pt_d[1]), "interaction_lo": float(ci_d[0, 1]), "interaction_hi": float(ci_d[1, 1])}


def analyze(pred, design, M, B, seed):
    import pandas as pd
    meta = M.cond_meta(pred)
    ev = M.eval_table(pred)
    ps = M.per_subject(ev)
    macro = M.macro_table(ps, meta, B, seed)
    singles, pairs, ladder = [], [], []
    for t in TARGETS:
        ro = design["readout"][t]
        for mode in MODES:
            for c in ro["singles"]:
                singles.append({"target": t, "mode": mode, "cid": c, **cell(macro, c, mode, t)})
            for a, b, ab in ro["pairs"]:
                pairs.append({"target": t, "mode": mode, "a": a, "b": b, "cid": ab, **cell(macro, ab, mode, t),
                              "delta_a": float(_row(macro, a, mode, t).delta_mae), "delta_b": float(_row(macro, b, mode, t).delta_mae),
                              **interaction(M, ps, a, b, ab, mode, t, B, seed)})
            for k, c in enumerate(ro["ladder"], 1):
                ladder.append({"target": t, "mode": mode, "step": k, "cid": c, **cell(macro, c, mode, t)})
    return ps, macro, pd.DataFrame(singles), pd.DataFrame(pairs), pd.DataFrame(ladder), M.failures_by_condition(pred)


def compare_3a(M, ps, ps3a, fails, fails3a, recentred, B, seed):
    import warnings
    with warnings.catch_warnings():                  # cells with no subject in one arm give all-NaN columns (reported as NaN)
        warnings.simplefilter("ignore", RuntimeWarning)
        return _compare_3a(M, ps, ps3a, fails, fails3a, recentred, B, seed)


def _compare_3a(M, ps, ps3a, fails, fails3a, recentred, B, seed):
    import numpy as np
    import pandas as pd
    rows = []
    fr = fails.set_index("cid").frac_failed
    fr3 = fails3a.set_index("cid").frac_failed
    subjects = sorted(set(ps.subject) | set(ps3a.subject))
    for t in TARGETS:
        for mode in MODES:
            piv = {}
            for name, p in (("3a", ps3a), ("3ar", ps)):
                x = p[(p["mode"] == mode) & (p.target == t)].pivot(index="subject", columns="cid", values="mae").reindex(subjects)
                piv[name] = x
            for c in recentred:
                d3a = (piv["3a"][c] - piv["3a"]["clean"]).to_numpy(float)
                dr = (piv["3ar"][c] - piv["3ar"]["clean"]).to_numpy(float)
                both = np.isfinite(d3a) & np.isfinite(dr)
                X = np.column_stack([np.where(both, d3a, np.nan), np.where(both, dr, np.nan)])
                _, ci, _, pt = M._boot(X, 0, B, seed)
                rows.append({"target": t, "mode": mode, "cid": c, "failed_frac_3a": float(fr3.get(c, np.nan)),
                             "failed_frac_3ar": float(fr.get(c, np.nan)), "n_subjects_3a": int(np.isfinite(d3a).sum()),
                             "n_subjects_3ar": int(np.isfinite(dr).sum()), "n_subjects_both": int(both.sum()),
                             "delta_mae_3a": float(np.nanmean(d3a)), "delta_mae_3ar": float(np.nanmean(dr)),
                             "change_3ar_minus_3a": float(pt[1]), "change_lo": float(ci[0, 1]), "change_hi": float(ci[1, 1])})
    return pd.DataFrame(rows)


def markdown(singles, pairs, ladder, meta, comp=None):
    f = lambda x: f"{x:+.3f}"
    iv = lambda r, a, b: f"[{f(r[a])}, {f(r[b])}]"
    L = ["# Phase-3 Stage-3A-R re-centred combined degradations (exploratory; no hypothesis, no category)", "",
         f"Subjects: {meta['n_subjects']}; paired dMAE vs clean, same mode; bootstrap {meta['B']} repetitions, seed {meta['seed']}, "
         "95 % percentile interval. Primary read-out calibration-free (cf); calibrated (cal) tables are in the CSV files.", ""]
    for t in TARGETS:
        L += [f"## {t}, calibration-free", "", "Singles at the Phase-2 hypothesis levels:", "", "| Condition | dMAE | 95 % interval |", "|---|---|---|"]
        for r in singles[(singles.target == t) & (singles["mode"] == "cf")].to_dict("records"):
            L.append(f"| {r['cid']} | {f(r['delta_mae'])} | {iv(r, 'delta_lo', 'delta_hi')} |")
        L += ["", "Pairs:", "", "| Pair | dMAE | 95 % interval | Interaction dMAE(a+b) - dMAE(a) - dMAE(b) | 95 % interval |", "|---|---|---|---|---|"]
        for r in pairs[(pairs.target == t) & (pairs["mode"] == "cf")].to_dict("records"):
            L.append(f"| {r['cid']} | {f(r['delta_mae'])} | {iv(r, 'delta_lo', 'delta_hi')} | {f(r['interaction'])} | {iv(r, 'interaction_lo', 'interaction_hi')} |")
        L += ["", "Joint ladder (step k: every parameter at grid index min(k, its hypothesis index)):", "",
              "| Step | Condition | dMAE | 95 % interval |", "|---|---|---|---|"]
        for r in ladder[(ladder.target == t) & (ladder["mode"] == "cf")].to_dict("records"):
            L.append(f"| {r['step']} | {r['cid']} | {f(r['delta_mae'])} | {iv(r, 'delta_lo', 'delta_hi')} |")
        L.append("")
    if comp is not None:
        L += ["## Re-centred conditions: Stage 3A-R vs Stage 3A (calibration-free)", "",
              "Failed windows and subjects per condition; change = paired dMAE(3A-R) - dMAE(3A) over subjects present in both.", "",
              "| Target | Condition | Failed 3A | Failed 3A-R | Subjects 3A / 3A-R | dMAE 3A | dMAE 3A-R | Change | 95 % interval |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in comp[comp["mode"] == "cf"].to_dict("records"):
            L.append(f"| {r['target']} | {r['cid']} | {100 * r['failed_frac_3a']:.1f} % | {100 * r['failed_frac_3ar']:.1f} % | "
                     f"{r['n_subjects_3a']} / {r['n_subjects_3ar']} | {f(r['delta_mae_3a'])} | {f(r['delta_mae_3ar'])} | "
                     f"{f(r['change_3ar_minus_3a'])} | {iv(r, 'change_lo', 'change_hi')} |")
        L.append("")
    L += ["Exploratory only (Specification v3.1 STAGE_3A_R): these results set no hypothesis and feed nothing into Stage 3B.", ""]
    return "\n".join(L)


def main(argv=None):
    import pandas as pd
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--assembled", "--p3a-analysis", "--protocol", "--pkg-root", "--p2screen-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    pfx = os.path.realpath(a.pkg_root)
    sys.path.insert(0, os.path.dirname(pfx))
    if sha_file(os.path.join(pfx, "analysis", "metrics.py")) != PINS["metrics"]:
        print("REFUSED: analysis/metrics.py differs from its pinned hash"); return 2
    M = importlib.import_module("pulsedb_afe.analysis.metrics")
    if os.path.realpath(M.__file__) != os.path.join(pfx, "analysis", "metrics.py"):
        print("REFUSED: metrics module not loaded from --pkg-root"); return 2
    if sha_file(a.protocol) != PINS["protocol"]:
        print("REFUSED: protocol hash differs"); return 2
    P = yaml.safe_load(open(a.protocol, encoding="utf-8"))
    V = load_pinned(os.path.join(a.p2screen_dir, "p2_screen_v1_1.py"), "p2_screen_v1_1", PINS["p2_screen_v1_1.py"])
    asm = os.path.realpath(a.assembled)
    with contextlib.redirect_stdout(io.StringIO()):
        ok = V.verify(asm) == 0
    man = json.load(open(os.path.join(asm, "run_manifest.json")))
    if not ok or man.get("mode") != "assemble" or man.get("version") != "p3ar_execute/1.0" or \
            man.get("selected_cohort_sha256") != PINS["selected_cohort_p2"]:
        print("REFUSED: assembled folder does not verify or is not the Stage-3A-R assembly of the signed Phase-2 cohort"); return 2
    a3 = os.path.realpath(a.p3a_analysis)
    with contextlib.redirect_stdout(io.StringIO()):
        ok3 = V.verify(a3) == 0
    if not ok3 or sha_file(os.path.join(a3, "run_manifest.json")) != PINS["p3a_analysis_manifest"]:
        print("REFUSED: Stage-3A analysis folder does not verify or is not the locked one"); return 2
    if man["runner_files"].get(os.path.basename(__file__)) != sha_file(os.path.abspath(__file__)):
        print("REFUSED: this analysis script differs from the one frozen with the Stage-3A-R run"); return 2
    design = man["design"]
    pred = pd.read_csv(os.path.join(asm, "predictions.csv"))
    if pred.subject.nunique() != N_COHORT or set(pred.cid.unique()) != set(man["conditions"]):
        print("REFUSED: predictions do not cover the cohort and the Stage-3A conditions"); return 2
    B, seed = int(P["bootstrap"]["repetitions"]), int(P["bootstrap"]["seed"])
    ps, macro, singles, pairs, ladder, fails = analyze(pred, design, M, B, seed)
    ps3a = pd.read_csv(os.path.join(a3, "per_subject_metrics.csv"))
    fails3a = pd.read_csv(os.path.join(a3, "failed_windows.csv"))
    if len(design.get("recentred", [])) != 21:
        print("REFUSED: design does not list the 21 re-centred conditions"); return 2
    comp = compare_3a(M, ps, ps3a, fails, fails3a, design["recentred"], B, seed)
    out = os.path.join(os.path.realpath(a.out_root), f"p3ar_analysis_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    meta = {"n_subjects": int(pred.subject.nunique()), "B": B, "seed": seed}
    for name, df in (("per_subject_metrics.csv", ps), ("summary_macro.csv", macro), ("singles.csv", singles), ("pairs.csv", pairs),
                     ("ladder.csv", ladder), ("failed_windows.csv", fails), ("recentred_vs_3a.csv", comp)):
        with open(os.path.join(out, name), "x", newline="") as f:
            df.to_csv(f, index=False)
    md = markdown(singles, pairs, ladder, meta, comp)
    with open(os.path.join(out, "stage3ar.md"), "x") as f:
        f.write(md)
    m = {"version": VERSION, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0, "assembled": asm,
         "assembled_manifest_sha256": sha_file(os.path.join(asm, "run_manifest.json")), "predictions_sha256": man["predictions_sha256"],
         "protocol_sha256": PINS["protocol"], "metrics_sha256": PINS["metrics"], "analysis_sha256": sha_file(os.path.abspath(__file__)),
         "p3a_analysis_manifest_sha256": PINS["p3a_analysis_manifest"],
         **meta, "outcome": "ANALYZED", "exit_code": 0}
    V.finalize(out, m)
    print(md)
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
