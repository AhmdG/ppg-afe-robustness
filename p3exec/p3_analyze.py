#!/usr/bin/env python3
"""P3-ANALYSIS-01 v1.0: frozen confirmatory analysis of the assembled Phase-3 Stage-3B predictions.

Frozen BEFORE any Stage-3B prediction exists (its SHA-256 is cited in the signed execution-freeze note and checked by
p3_execute.py; the assembled folder must list this file's hash among its runner files). Uses the package's own, unchanged
metric code (pulsedb_afe/analysis/metrics.py, afcb65c6...):
  eval_table -> per_subject (noise realisations averaged within subject) -> macro_table (subject-level paired bootstrap,
  multinomial weights, B = 2,000, seed 20261014, 95 % percentile interval) -> tolerance_table (descriptive).
Hypotheses, read from p3_protocol_FROZEN.yaml (10fa1e49...), each evaluated separately with the Phase-2 categories
(p2exec/p2_analyze.py categorize, 66cc9c7c..., unchanged):
  confirmed                      upper bound of the 95 % interval of paired dMAE vs clean, same mode, < +1.0 mmHg
  evidence_against_preservation  lower bound >= +1.0 mmHg
  inconclusive                   otherwise
Two families, each claimed separately by intersection-union (the family claim holds only if every cell is confirmed):
  A    A1 SBP / A2 DBP: second-order low-pass 6 Hz, calibration-free
  C10  ten one-point-calibration cells (earliest segment), first-order filters
Pre-specified descriptive cells (no hypothesis): A3, A4 (second-order high-pass), SBP low-pass 6 Hz and SBP clip 0.9 under
one-point calibration. No correction across the two family claims (D-18): at most 2.5 % per family, at most 5 % across both.
Everything else (other modes, secondary metrics, tolerance table, E0 diagnostics) is descriptive. Reads only the verified
assembled folder and the protocol; opens no recording; writes a new folder.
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

VERSION = "p3_analyze/1.0"
PINS = {
    "metrics": "afcb65c67d383644a8685ef9e4c7e14873e7bd56d4a3f9d86d4060d23414eba8",
    "protocol": "10fa1e496968bfde5d7f908c26b7031f250299154c1e86dcaac73e0c7a773a32",
    "p2_analyze.py": "66cc9c7c7424852c5c25d0f5f6b2b1be381acfb14bee70ed42ddef5181935fa0",
    "p2_screen_v1_1.py": "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657",
    "selected_cohort": "6c16386d8759b24dad4c5f924f9b78cdebb44589f108fe907a4d867eb7faaeb2",
}
N_TARGET = 290
MODE_KEY = {"cf": "cf", "cal": "cal"}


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


def cell_row(macro, cell, categorize, hypothesis=True):
    import math
    sel = lambda cid: macro[(macro.cid == cid) & (macro["mode"] == MODE_KEY[cell["mode"]]) & (macro.target == cell["target"])]
    r, c = sel(cell["cid"]), sel("clean")
    if len(r) != 1 or len(c) != 1:
        raise SystemExit(f"REFUSED: cell {cell['id']} ({cell['target']} {cell['cid']} {cell['mode']}) not found exactly once")
    r, c = r.iloc[0], c.iloc[0]
    lo, hi = float(r.delta_lo), float(r.delta_hi)
    return {"id": cell["id"], "target": cell["target"], "cid": cell["cid"], "mode": cell["mode"], "n_subjects": int(r.n_subjects),
            "mae_clean": float(c.mae), "delta_mae": float(r.delta_mae), "ci95_lo": lo, "ci95_hi": hi, "margin_mmHg": 1.0,
            "category": categorize(lo, hi) if hypothesis else "descriptive (no hypothesis)",
            "delta_centered": float(r.delta_centered), "dcentered_lo": float(r.dcentered_lo), "dcentered_hi": float(r.dcentered_hi),
            "delta_pearson": float(r.delta_pearson), "dpearson_lo": float(r.dpearson_lo), "dpearson_hi": float(r.dpearson_hi),
            "delta_bias_point": float(r.bias) - float(c.bias),
            "delta_pred_std_point": (float(r.pred_std) - float(c.pred_std)) if math.isfinite(float(c.pred_std)) else float("nan")}


def analyze(pred, P, M, categorize):
    B, seed = int(P["bootstrap"]["repetitions"]), int(P["bootstrap"]["seed"])
    meta = M.cond_meta(pred)
    ev = M.eval_table(pred)
    ps = M.per_subject(ev)
    macro = M.macro_table(ps, meta, B, seed)
    tol = M.tolerance_table(macro, (0.5, 1.0, 2.0))
    fails = M.failures_by_condition(pred)
    e0 = M.e0_diagnostics(ev, ps)
    fams, hyp = {}, []
    for name, f in P["hypotheses"]["families"].items():
        rows = [dict(cell_row(macro, c, categorize), family=name) for c in f["cells"]]
        hyp += rows
        fams[name] = {"claim": f["claim"], "n_cells": len(rows), "n_confirmed": sum(r["category"] == "confirmed" for r in rows),
                      "family_claim_holds": all(r["category"] == "confirmed" for r in rows)}
    desc = [cell_row(macro, c, categorize, hypothesis=False) for c in P["descriptive"]]
    return ps, macro, tol, fails, e0, hyp, desc, fams


def markdown(hyp, desc, fams, meta):
    f = lambda x: f"{x:+.3f}"
    L = ["# Phase-3 Stage-3B confirmatory hypotheses (paired dMAE vs clean, same mode, margin +1.0 mmHg)", "",
         f"Subjects: {meta['n_subjects']}; bootstrap {meta['B']} repetitions, seed {meta['seed']}, 95 % percentile interval.", "",
         "| Family | ID | Target | Condition | Mode | dMAE (mmHg) | 95 % interval | Category |", "|---|---|---|---|---|---|---|---|"]
    for h in hyp:
        L.append(f"| {h['family']} | {h['id']} | {h['target']} | {h['cid']} | {h['mode']} | {f(h['delta_mae'])} | [{f(h['ci95_lo'])}, {f(h['ci95_hi'])}] | {h['category']} |")
    L += [""]
    for n, v in fams.items():
        L.append(f"Family {n}: {v['n_confirmed']} of {v['n_cells']} confirmed; family claim (intersection-union): {'holds' if v['family_claim_holds'] else 'does not hold'}.")
    L += ["The two family claims are made separately; no correction across them (D-18): at most 2.5 % per family, at most 5 % across both.",
          "", "Pre-specified descriptive cells (no hypothesis):", "", "| ID | Target | Condition | Mode | dMAE (mmHg) | 95 % interval |", "|---|---|---|---|---|---|"]
    for d in desc:
        L.append(f"| {d['id']} | {d['target']} | {d['cid']} | {d['mode']} | {f(d['delta_mae'])} | [{f(d['ci95_lo'])}, {f(d['ci95_hi'])}] |")
    L += ["", "All other outputs in this folder are descriptive.", ""]
    return "\n".join(L)


def main(argv=None):
    import pandas as pd
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--assembled", "--protocol", "--pkg-root", "--p2exec-dir", "--p2screen-dir", "--out-root"):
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
    A2 = load_pinned(os.path.join(a.p2exec_dir, "p2_analyze.py"), "p2_analyze_pinned", PINS["p2_analyze.py"])
    V = load_pinned(os.path.join(a.p2screen_dir, "p2_screen_v1_1.py"), "p2_screen_v1_1", PINS["p2_screen_v1_1.py"])
    asm = os.path.realpath(a.assembled)
    with contextlib.redirect_stdout(io.StringIO()):
        ok = V.verify(asm) == 0
    man = json.load(open(os.path.join(asm, "run_manifest.json")))
    if not ok or man.get("mode") != "assemble" or man.get("selected_cohort_sha256") != PINS["selected_cohort"]:
        print("REFUSED: assembled folder does not verify or is not the signed cohort"); return 2
    if man["runner_files"].get(os.path.basename(__file__)) != sha_file(os.path.abspath(__file__)):
        print("REFUSED: this analysis script differs from the one frozen with the execution run"); return 2
    pred = pd.read_csv(os.path.join(asm, "predictions.csv"))
    want_cids = {c["cid"] for c in P["conditions"]}
    if pred.subject.nunique() != N_TARGET or set(pred.cid.unique()) != want_cids:
        print("REFUSED: predictions do not cover the cohort and the 13 conditions"); return 2
    ps, macro, tol, fails, e0, hyp, desc, fams = analyze(pred, P, M, A2.categorize)
    out = os.path.join(os.path.realpath(a.out_root), f"p3_analysis_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    meta = {"n_subjects": int(pred.subject.nunique()), "B": int(P["bootstrap"]["repetitions"]), "seed": int(P["bootstrap"]["seed"])}
    for name, df in (("per_subject_metrics.csv", ps), ("summary_macro.csv", macro), ("tolerance_table_descriptive.csv", tol),
                     ("failed_windows.csv", fails), ("hypotheses.csv", pd.DataFrame(hyp)), ("descriptive_cells.csv", pd.DataFrame(desc))):
        with open(os.path.join(out, name), "x", newline="") as f:
            df.to_csv(f, index=False)
    for name, obj in (("e0_diagnostics.json", e0), ("families.json", fams)):
        with open(os.path.join(out, name), "x") as f:
            json.dump(obj, f, indent=2)
    md = markdown(hyp, desc, fams, meta)
    with open(os.path.join(out, "hypotheses.md"), "x") as f:
        f.write(md)
    m = {"version": VERSION, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0, "assembled": asm,
         "assembled_manifest_sha256": sha_file(os.path.join(asm, "run_manifest.json")), "predictions_sha256": man["predictions_sha256"],
         "protocol_sha256": PINS["protocol"], "metrics_sha256": PINS["metrics"], "analysis_sha256": sha_file(os.path.abspath(__file__)),
         **meta, "families": fams, "n_confirmed": sum(h["category"] == "confirmed" for h in hyp), "outcome": "ANALYZED", "exit_code": 0}
    V.finalize(out, m)
    print(md)
    print("Run folder:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
