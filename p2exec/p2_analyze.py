#!/usr/bin/env python3
"""P2-ANALYSIS-01: frozen confirmatory analysis of the assembled Phase-2 predictions (v1.0).

Frozen BEFORE any Phase-2 prediction exists (its SHA-256 is cited in the signed execution-freeze note and checked by
p2_execute.py). Uses the package's own, unchanged metric code (pulsedb_afe.analysis.metrics, hash-pinned):
  eval_table -> per_subject (noise realizations averaged within subject) -> macro_table (subject-level paired
  bootstrap, multinomial weights, 2,000 repetitions, seed 20261014, 95 % percentile interval) -> tolerance_table.
Hypotheses (frozen protocol, section `hypotheses`): for each target (SBP, DBP) and each of the six parameters, at the
frozen level, calibration-free mode, paired delta-MAE versus clean:
  confirmed                       upper bound of the 95 % interval  < +1.0 mmHg
  evidence_against_preservation   lower bound of the 95 % interval >= +1.0 mmHg (whole interval at/above the margin)
  inconclusive                    otherwise (interval crosses +1.0 mmHg)
Each hypothesis is evaluated separately; no multiplicity correction; all twelve are reported; the conjunction is
claimed only by intersection-union, i.e. only if all twelve are confirmed. Everything else (other levels, modes,
secondary metrics, tolerance table, E0 diagnostics) is descriptive.
Reads only the assembled folder (verified) and the protocol; opens no recording. Writes a new folder.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
import secrets
import datetime as dt

VERSION = "p2_analyze/1.0"
EXPECTED_PROTOCOL = "964f537d1b94d6a99733baf9d49f41174b78015a1761fc1312ec1c604ff147a7"
EXPECTED_METRICS = "afcb65c67d383644a8685ef9e4c7e14873e7bd56d4a3f9d86d4060d23414eba8"
EXPECTED_SCREEN_V11 = "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657"
EXPECTED_COHORT = "fbc45cacbcbc8df32d307f55d1bf1b82e73e0335c037b5c3742c538fcfd4c90b"
MARGIN = 1.0
PARAMS = ("lpf_hz", "hpf_hz", "snr_db", "fs_hz", "bits", "clip_rel")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def categorize(lo, hi, margin=MARGIN):
    import math
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not_evaluable"
    if hi < margin:
        return "confirmed"
    if lo >= margin:
        return "evidence_against_preservation"
    return "inconclusive"


def hypotheses_table(macro, protocol):
    rows = []
    for t in ("SBP", "DBP"):
        for p in PARAMS:
            lv = float(protocol["hypotheses"][t][p])
            cid = f"{p}={lv:g}"
            r = macro[(macro.cid == cid) & (macro["mode"] == "cf") & (macro.target == t)]
            if len(r) != 1:
                raise SystemExit(f"REFUSED: hypothesis cell {t} {cid} not found exactly once in the macro table")
            r = r.iloc[0]
            rows.append({"target": t, "param": p, "level": lv, "cid": cid, "mode": "calibration_free",
                         "n_subjects": int(r.n_subjects), "mae_clean_cf": None, "delta_mae": float(r.delta_mae),
                         "ci95_lo": float(r.delta_lo), "ci95_hi": float(r.delta_hi), "margin_mmHg": MARGIN,
                         "category": categorize(float(r.delta_lo), float(r.delta_hi))})
    for row in rows:
        c = macro[(macro.cid == "clean") & (macro["mode"] == "cf") & (macro.target == row["target"])]
        row["mae_clean_cf"] = float(c.iloc[0].mae)
    return rows


def analyze(pred, protocol, M):
    B, seed = int(protocol["bootstrap"]["repetitions"]), int(protocol["bootstrap"]["seed"])
    meta = M.cond_meta(pred)
    ev = M.eval_table(pred)
    ps = M.per_subject(ev)
    macro = M.macro_table(ps, meta, B, seed)
    tol = M.tolerance_table(macro, (0.5, 1.0, 2.0))
    fails = M.failures_by_condition(pred)
    e0 = M.e0_diagnostics(ev, ps)
    hyp = hypotheses_table(macro, protocol)
    return ps, macro, tol, fails, e0, hyp


def markdown(hyp, meta):
    L = ["# Phase-2 confirmatory hypotheses (calibration-free, paired delta-MAE vs clean, margin +1.0 mmHg)", "",
         f"Subjects: {meta['n_subjects']}; bootstrap {meta['B']} repetitions, seed {meta['seed']}, 95 % percentile interval.", "",
         "| Target | Parameter | Level | delta-MAE (mmHg) | 95 % interval | Category |", "|---|---|---|---|---|---|"]
    for h in hyp:
        L.append(f"| {h['target']} | {h['param']} | {h['level']:g} | {h['delta_mae']:+.3f} | [{h['ci95_lo']:+.3f}, {h['ci95_hi']:+.3f}] | {h['category']} |")
    n_conf = sum(h["category"] == "confirmed" for h in hyp)
    L += ["", f"Confirmed: {n_conf} of 12. Conjunction (intersection-union, all twelve confirmed): {'yes' if n_conf == 12 else 'no'}.",
          "Predeclared underpowered: SBP low-pass 4 Hz, DBP SNR 10 dB (frozen protocol, planning).",
          "All other outputs in this folder are descriptive.", ""]
    return "\n".join(L)


def main(argv=None):
    import pandas as pd
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--assembled", "--protocol", "--pkg-root", "--p2screen-dir", "--out-root"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.realpath(a.pkg_root)))
    sys.path.insert(0, os.path.realpath(a.p2screen_dir))
    pfx = os.path.realpath(a.pkg_root)
    if sha_file(os.path.join(pfx, "analysis", "metrics.py")) != EXPECTED_METRICS:
        print("REFUSED: analysis/metrics.py differs from its pinned hash"); return 2
    M = importlib.import_module("pulsedb_afe.analysis.metrics")
    if os.path.realpath(M.__file__) != os.path.join(pfx, "analysis", "metrics.py"):
        print("REFUSED: metrics module not loaded from --pkg-root"); return 2
    if sha_file(a.protocol) != EXPECTED_PROTOCOL:
        print("REFUSED: protocol hash differs"); return 2
    protocol = yaml.safe_load(open(a.protocol, encoding="utf-8"))
    if sha_file(os.path.join(os.path.realpath(a.p2screen_dir), "p2_screen_v1_1.py")) != EXPECTED_SCREEN_V11:
        print("REFUSED: p2_screen_v1_1.py differs from its pinned hash"); return 2
    import p2_screen_v1_1 as V                                    # only for verify/finalize helpers
    asm = os.path.realpath(a.assembled)
    with contextlib.redirect_stdout(io.StringIO()):
        ok = V.verify(asm) == 0
    man = json.load(open(os.path.join(asm, "run_manifest.json")))
    if not ok or man.get("mode") != "assemble" or man.get("selected_cohort_sha256") != EXPECTED_COHORT:
        print("REFUSED: assembled folder does not verify or is not the signed cohort"); return 2
    here = os.path.basename(__file__)
    if man["runner_files"].get(here) != sha_file(os.path.abspath(__file__)):
        print("REFUSED: this analysis script differs from the one frozen with the execution run"); return 2
    pred = pd.read_csv(os.path.join(asm, "predictions.csv"))
    n_sub = pred.subject.nunique()
    if n_sub != int(protocol["planning"]["N_target"]) or pred.cid.nunique() != int(protocol["execution_plan"]["conditions"]["count"]):
        print("REFUSED: predictions do not cover the cohort and the 37 conditions"); return 2
    ps, macro, tol, fails, e0, hyp = analyze(pred, protocol, M)
    out = os.path.join(os.path.realpath(a.out_root), f"p2_analysis_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    meta = {"n_subjects": int(n_sub), "B": int(protocol["bootstrap"]["repetitions"]), "seed": int(protocol["bootstrap"]["seed"])}
    for name, df in (("per_subject_metrics.csv", ps), ("summary_macro.csv", macro), ("tolerance_table_descriptive.csv", tol),
                     ("failed_windows.csv", fails), ("hypotheses.csv", pd.DataFrame(hyp))):
        with open(os.path.join(out, name), "x", newline="") as f:
            df.to_csv(f, index=False)
    with open(os.path.join(out, "e0_diagnostics.json"), "x") as f:
        json.dump(e0, f, indent=2)
    with open(os.path.join(out, "hypotheses.md"), "x") as f:
        f.write(markdown(hyp, meta))
    m = {"version": VERSION, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0,
         "assembled": asm, "assembled_manifest_sha256": sha_file(os.path.join(asm, "run_manifest.json")),
         "predictions_sha256": man["predictions_sha256"], "protocol_sha256": EXPECTED_PROTOCOL, "metrics_sha256": EXPECTED_METRICS,
         "analysis_sha256": sha_file(os.path.abspath(__file__)), **meta,
         "n_confirmed": sum(h["category"] == "confirmed" for h in hyp), "outcome": "ANALYZED", "exit_code": 0}
    V.finalize(out, m)
    print(markdown(hyp, meta))
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
