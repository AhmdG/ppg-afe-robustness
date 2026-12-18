"""Audit a finished sweep directory against Specification v2.0 (works for pre-v0.4.0 runs too). Torch-free.

    python -m pulsedb_afe.tools.audit_run --run-dir runs/sweep [--expect-subjects 144] [--json audit.json]

Checks: checkpoint SHA256 == spec; executable study settings == spec (via run_meta.json); conditions present vs the
study grid; one calibration row per (subject, condition, realisation); noise realisations per SNR level; failed-window
share; subject count; whether a run_manifest.json exists (new runs) and what it says.  Exit 1 on any FAIL.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import pandas as pd

from ..experiments.design import build_conditions
from ..provenance import effective_settings
from .check_spec_vs_config import EMBEDDED_SPEC, Report, check_settings, expected_study, load_spec


def audit(run_dir: Path, expect_subjects: int | None = 144) -> Report:
    rep = Report()
    spec = load_spec(EMBEDDED_SPEC)
    meta_p = run_dir / "run_meta.json"
    if not meta_p.exists():
        rep.add("run_meta.json present", "FAIL", True, False); return rep
    meta = json.loads(meta_p.read_text()); study = meta["study"]
    fp = meta.get("fingerprints") or {}
    rep.eq("checkpoint SHA256 SBP == spec", spec.MODEL.sha256_sbp, str(fp.get("SBP", "")).lower())
    rep.eq("checkpoint SHA256 DBP == spec", spec.MODEL.sha256_dbp, str(fp.get("DBP", "")).lower())
    e2b = str((study.get("specification") or {}).get("phase", "")).startswith("e2b")
    sub = Report(); check_settings(sub, study, spec, e2b)
    for r in sub.rows:
        rep.rows.append({**r, "check": "settings: " + r["check"]})
    pred = pd.read_csv(run_dir / "predictions.csv", usecols=["cid", "param", "rep", "subject", "role", "SBP_hat", "DBP_hat"])
    only = tuple(sorted(set(pred.param) - {"clean"}))
    exp_conds = build_conditions(study, only)
    got, exp = set(pred.cid), {c.cid for c in exp_conds}
    rep.eq("conditions present == study grid for the swept parameters", sorted(exp), sorted(got))
    rep.add("parameters swept in this run", "INFO", None, list(only))
    n_subj = pred.subject.nunique()
    if expect_subjects:
        rep.eq(f"subjects == {expect_subjects}", expect_subjects, n_subj)
    else:
        rep.add("subjects", "INFO", None, n_subj)
    cal = pred[pred.role == "cal"].groupby(["subject", "cid", "rep"]).size()
    rep.eq("exactly one calibration row per (subject, condition, realisation)", True, bool((cal == 1).all()))
    reps = pred[pred.param == "snr_db"].groupby("cid").rep.nunique()
    if len(reps):
        rep.eq("noise realisations per SNR level", int(effective_settings(study)["afe"]["noise_repetitions"]), sorted(set(reps))[0] if reps.nunique() == 1 else sorted(set(reps)))
    nf = float(pred.SBP_hat.isna().mean())
    rep.add("share of failed windows (NaN predictions)", "PASS" if nf == 0 else "INFO", 0.0, nf)
    qn = pred[(pred.role == "query") & (pred.cid == "clean")].groupby("subject").size()
    cap = int(effective_settings(study)["calibration"]["max_query_segments_per_subject"])
    rep.eq(f"queries per subject <= {cap}", True, bool((qn <= cap).all()))
    rep.add("query segments per subject (min/median/max)", "INFO", None, [int(qn.min()), float(qn.median()), int(qn.max())])
    man = run_dir / "run_manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        rep.add("run_manifest.json", "INFO", None, {k: m.get(k) for k in ("package_version", "seed_mode", "checkpoints_match_spec", "code_sha256")})
        rep.eq("manifest: checkpoints_match_spec", True, m.get("checkpoints_match_spec"))
    else:
        rep.add("run_manifest.json", "INFO", None, "absent (run made before v0.4.0)", "settings taken from run_meta.json; code version not recorded")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--expect-subjects", type=int, default=144, help="0 = do not check")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = audit(a.run_dir, a.expect_subjects or None)
    w = max(len(r["check"]) for r in rep.rows)
    for r in rep.rows:
        extra = "" if r["status"] == "PASS" else f"  expected={r['expected']!r} actual={r['actual']!r}  {r['note']}"
        print(f"{r['status']:9s} {r['check']:<{w}s}{extra}")
    n = rep.n
    print(f"\n{n['PASS']} PASS, {n['FAIL']} FAIL, {n['DEVIATION']} DEVIATION, {n['OPEN']} OPEN, {n['INFO']} INFO")
    if a.json:
        a.json.write_text(json.dumps({"summary": dict(n), "checks": rep.rows}, indent=2, default=str))
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
