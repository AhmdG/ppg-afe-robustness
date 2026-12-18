"""python -m pulsedb_afe.analysis.summarize --run-dir runs/sweep  -> CSV/JSON tables."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import yaml

from . import metrics as M


def summarize(run_dir: Path, study_path: Path, B: int | None = None) -> dict:
    study = yaml.safe_load(open(study_path))["metrics"]
    B = B or int(study["bootstrap_repetitions"])
    pred = pd.read_csv(run_dir / "predictions.csv")
    meta = M.cond_meta(pred)
    ev = M.eval_table(pred)
    ps = M.per_subject(ev)
    macro = M.macro_table(ps, meta, B, int(study["bootstrap_seed"]))
    tol = M.tolerance_table(macro, study["degradation_thresholds_mmHg"])
    fails = M.failures_by_condition(pred)
    e0 = M.e0_diagnostics(ev, ps)
    ps.to_csv(run_dir / "per_subject_metrics.csv", index=False)
    macro.to_csv(run_dir / "summary_macro.csv", index=False)
    tol.to_csv(run_dir / "tolerance_table.csv", index=False)
    fails.to_csv(run_dir / "failed_windows.csv", index=False)
    (run_dir / "e0_diagnostics.json").write_text(json.dumps(e0, indent=2))
    return {"e0": e0, "macro": macro, "tolerance": tol}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "study.yaml")
    ap.add_argument("--bootstrap", type=int, default=0)
    a = ap.parse_args(argv)
    r = summarize(a.run_dir, a.study, a.bootstrap or None)
    print(json.dumps(r["e0"], indent=2))
    cols = ["cid", "mode", "target", "mae", "delta_mae", "delta_lo", "delta_hi"]
    print(r["macro"][cols].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
