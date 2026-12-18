"""Paired S1-S6 comparison against the main run (Specification v2.0, SENSITIVITY_ANALYSES). Torch-free.

Verdict (spec): a choice is 'immaterial' if, for EVERY (parameter, target) of the calibration-free
headline rule (conservative, 1 mmHg), the tolerated level moves by <= 1 grid step; otherwise the dependence
is a RESULT and is reported.  Everything else here (other rules / modes / thresholds, paired delta
differences, query overlap) is descriptive context and never changes the verdict.

    python -m pulsedb_afe.analysis.sensitivity_compare --main-run runs/sweep \
        --sens S1=runs/S1_noise_reference_segment --sens S4=runs/S4_analog_order_2 --out-dir runs/sensitivity_report
Each run directory must already contain summarize outputs (per_subject_metrics.csv, summary_macro.csv, tolerance_table.csv).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..experiments.sensitivity import ALL_PARAMS, SENSITIVITIES, build_sensitivity_study
from ..provenance import diff_settings

HEADLINE = dict(mode="cf", rule="conservative", threshold_mmHg=1.0)
STEP_LIMIT = 1
REQUIRED = ("per_subject_metrics.csv", "summary_macro.csv", "tolerance_table.csv")


class Run:
    def __init__(self, path: Path):
        self.path = Path(path)
        miss = [f for f in REQUIRED if not (self.path / f).exists()]
        if miss:
            raise FileNotFoundError(f"{self.path}: missing {miss}; run `python -m pulsedb_afe.analysis.summarize "
                                    f"--run-dir {self.path} --study <study.yaml>` first")
        self.ps = pd.read_csv(self.path / "per_subject_metrics.csv")
        self.macro = pd.read_csv(self.path / "summary_macro.csv")
        self.tol = pd.read_csv(self.path / "tolerance_table.csv")
        meta = self.path / "run_meta.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        self.study = self.meta.get("study")
        man = self.path / "run_manifest.json"
        self.manifest = json.loads(man.read_text()) if man.exists() else None

    @property
    def params(self):
        return [p for p in dict.fromkeys(self.macro.param) if p != "clean"]

    def levels(self, param):
        g = self.macro[(self.macro.param == param) & (self.macro["mode"] == "cf") & (self.macro.target == "SBP")]
        return list(g.level)


def tolerated_index(tol_row, levels) -> int:
    """-1 = even the mildest level violates; len-1 = 'ALL' (no violation anywhere: lower bound only)."""
    t = tol_row.tolerated_level
    if pd.isna(t):
        return -1
    return int(np.argmin(np.abs(np.asarray(levels, float) - float(t))))


def tolerance_index_table(run: Run) -> pd.DataFrame:
    rows = []
    for r in run.tol.itertuples(index=False):
        lv = run.levels(r.param)
        idx = tolerated_index(r, lv)
        rows.append(dict(param=r.param, mode=r.mode, target=r.target, threshold_mmHg=r.threshold_mmHg, rule=r.rule,
                         tolerated_level=None if idx < 0 else lv[idx], idx=idx, n_levels=len(lv),
                         is_all=bool(pd.isna(r.first_violating_level)), non_monotone=bool(r.non_monotone)))
    return pd.DataFrame(rows)


def tolerance_shifts(main: Run, sens: Run) -> pd.DataFrame:
    key = ["param", "mode", "target", "threshold_mmHg", "rule"]
    a, b = tolerance_index_table(main), tolerance_index_table(sens)
    for p in set(a.param) & set(b.param):
        if not np.allclose(main.levels(p), sens.levels(p)):
            raise ValueError(f"grid for {p} differs between runs: {main.levels(p)} vs {sens.levels(p)}")
    m = a.merge(b, on=key, suffixes=("_main", "_sens"))
    m["shift_steps"] = m.idx_sens - m.idx_main
    return m


def headline_verdict(shifts: pd.DataFrame, affected: tuple, run_params: list) -> dict:
    h = shifts[(shifts["mode"] == HEADLINE["mode"]) & (shifts.rule == HEADLINE["rule"])
               & np.isclose(shifts.threshold_mmHg, HEADLINE["threshold_mmHg"])].copy()
    missing = [p for p in affected if p not in run_params]
    not_run_unaffected = [p for p in ALL_PARAMS if p not in run_params and p not in affected]
    out = {"n_cells": int(len(h)), "affected_params": list(affected), "affected_params_missing_from_run": missing,
           "params_not_run_unchanged_by_construction": not_run_unaffected,
           "max_abs_shift_steps": int(h.shift_steps.abs().max()) if len(h) else None,
           "cells": h[["param", "target", "tolerated_level_main", "tolerated_level_sens", "shift_steps",
                       "is_all_main", "is_all_sens", "non_monotone_main", "non_monotone_sens"]].to_dict("records")}
    if missing or not len(h):
        out["verdict"] = "INCOMPLETE"
        out["reason"] = f"affected parameter(s) not run: {missing}" if missing else "no comparable headline cells"
    elif out["max_abs_shift_steps"] <= STEP_LIMIT:
        out["verdict"] = "immaterial"
        out["reason"] = f"every (parameter, target) headline tolerated level moved by <= {STEP_LIMIT} grid step"
    else:
        worst = h.loc[h.shift_steps.abs() > STEP_LIMIT, ["param", "target", "shift_steps"]]
        out["verdict"] = "RESULT (report the dependence)"
        out["reason"] = "moved by > 1 grid step: " + "; ".join(f"{r.param}/{r.target} {r.shift_steps:+d}" for r in worst.itertuples())
    flips = h[(h.is_all_main != h.is_all_sens) | (h.non_monotone_main != h.non_monotone_sens)]
    out["notes"] = [f"{r.param}/{r.target}: ALL {r.is_all_main}->{r.is_all_sens}, non-monotone {r.non_monotone_main}->{r.non_monotone_sens}"
                    for r in flips.itertuples()]
    return out


def paired_delta_diff(main: Run, sens: Run, B: int = 2000, seed: int = 20261014,
                      metrics=("mae", "mae_c", "pearson")) -> pd.DataFrame:
    """Per subject: delta_sens(subject) - delta_main(subject), delta = metric(theta) - metric(clean), same mode.
    Subject-level paired bootstrap (multinomial weights, 95 % percentile) over subjects present in BOTH runs."""
    common = sorted(set(main.ps.subject) & set(sens.ps.subject))
    if not common:
        raise ValueError("no subjects in common")
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(common), np.full(len(common), 1.0 / len(common)), size=B).astype(float)
    rows = []
    for t in ("SBP", "DBP"):
        for mode in sorted(set(main.ps["mode"]) & set(sens.ps["mode"])):
            for k in metrics:
                def delta(run):
                    s = run.ps[(run.ps.target == t) & (run.ps["mode"] == mode) & run.ps.subject.isin(common)]
                    piv = s.pivot(index="subject", columns="cid", values=k).reindex(common)
                    return piv.sub(piv["clean"], axis=0)
                dm, ds = delta(main), delta(sens)
                for cid in [c for c in ds.columns if c in dm.columns and c != "clean"]:
                    x = (ds[cid] - dm[cid]).to_numpy(float)
                    v = np.isfinite(x)
                    den = W @ v.astype(float)
                    boot = (W @ np.where(v, x, 0.0)) / np.where(den > 0, den, np.nan)
                    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                    meta = main.macro[main.macro.cid == cid].iloc[0]
                    rows.append(dict(cid=cid, param=meta.param, level=meta.level, target=t, mode=mode, metric=k,
                                     n_subjects=int(v.sum()), mean_delta_main=float(np.nanmean(dm[cid])),
                                     mean_delta_sens=float(np.nanmean(ds[cid])),
                                     mean_diff=float(np.nanmean(x)), diff_lo=float(lo), diff_hi=float(hi)))
    return pd.DataFrame(rows)


def query_overlap(main_pred: Path, sens_pred: Path) -> pd.DataFrame:
    """Jaccard overlap of the query segments per subject (clean condition, rep 0). Informative for S3 / S6."""
    def q(p):
        d = pd.read_csv(p, usecols=["subject", "cid", "rep", "role", "segment_index"])
        d = d[(d.cid == "clean") & (d.rep == 0) & (d.role == "query")]
        return d.groupby("subject").segment_index.apply(set)
    a, b = q(main_pred), q(sens_pred)
    rows = [dict(subject=s, n_main=len(a[s]), n_sens=len(b[s]), jaccard=len(a[s] & b[s]) / len(a[s] | b[s]))
            for s in sorted(set(a.index) & set(b.index))]
    return pd.DataFrame(rows)


def study_check(main: Run, sens: Run, sid: str) -> dict:
    """The sensitivity run must differ from the main run ONLY in the keys declared for S<k>."""
    if not main.study or not sens.study:
        return {"checked": False, "reason": "run_meta.json (with study) missing in one of the runs"}
    declared = set(diff_settings(main.study, build_sensitivity_study(main.study, sid)))
    actual = diff_settings(main.study, sens.study)
    res = {"checked": True, "declared_keys": sorted(declared), "actual_diff": {k: list(v) for k, v in actual.items()},
           "unexpected_keys": sorted(set(actual) - declared), "declared_but_not_changed": sorted(declared - set(actual))}
    res["ok"] = not res["unexpected_keys"] and not res["declared_but_not_changed"]
    fa, fb = main.meta.get("fingerprints"), sens.meta.get("fingerprints")
    res["same_checkpoints"] = (fa == fb) if (fa and fb) else None
    return res


def compare_one(sid: str, main: Run, sens: Run, B: int) -> dict:
    affected = SENSITIVITIES[sid][3]
    shifts = tolerance_shifts(main, sens)
    out = {"sid": sid, "name": SENSITIVITIES[sid][0], "description": SENSITIVITIES[sid][1],
           "run_dir": str(sens.path), "n_subjects_main": int(main.ps.subject.nunique()),
           "n_subjects_sens": int(sens.ps.subject.nunique()),
           "subjects_only_in_main": sorted(set(main.ps.subject) - set(sens.ps.subject)),
           "subjects_only_in_sens": sorted(set(sens.ps.subject) - set(main.ps.subject)),
           "study_check": study_check(main, sens, sid), "headline": headline_verdict(shifts, affected, sens.params)}
    chk = out["study_check"]
    if chk.get("checked") and (not chk["ok"] or chk["same_checkpoints"] is False):
        out["headline"]["verdict"] = "INVALID RUN (settings/checkpoints differ from the declared sensitivity)"
    return out, shifts


def phase1_check(main: Run) -> dict:
    """Does the MAIN run reproduce the exploratory Phase-1 table frozen in the spec (SBP/DBP, cf, conservative, 1 mmHg)?"""
    from ..spec import afe_bp_specification_v2_0 as spec
    t = tolerance_index_table(main)
    h = t[(t["mode"] == "cf") & (t.rule == "conservative") & np.isclose(t.threshold_mmHg, 1.0)]
    res = {}
    for r in h.itertuples():
        exp = spec.PHASE1_TOLERATED_AT_1MMHG[r.target].get(r.param)
        got = "ALL" if r.is_all else r.tolerated_level
        ok = (exp == "ALL" and got == "ALL") or (exp != "ALL" and got != "ALL" and got is not None and np.isclose(float(got), float(exp)))
        res[f"{r.target}/{r.param}"] = {"spec": exp, "main_run": got, "match": bool(ok)}
    return res


def to_markdown(summary: dict) -> str:
    L = ["# Sensitivity analyses S1-S6 vs main run", "",
         "Verdict rule (Specification v2.0): immaterial iff every (parameter, target) headline tolerated level "
         "(calibration-free, conservative, 1 mmHg) moves by <= 1 grid step; otherwise the dependence is a result.", ""]
    p1 = summary.get("main_vs_spec_phase1")
    if p1:
        bad = [k for k, v in p1.items() if not v["match"]]
        L += [f"Main run vs spec Phase-1 table: {'all ' + str(len(p1)) + ' cells match' if not bad else 'MISMATCH in ' + ', '.join(bad)}", ""]
    L += ["| S | change | subjects (main/sens) | verdict | max shift (steps) | run valid |", "|---|---|---|---|---|---|"]
    for r in summary["sensitivities"]:
        c = r["study_check"]
        L.append(f"| {r['sid']} | {r['description']} | {r['n_subjects_main']}/{r['n_subjects_sens']} | {r['headline']['verdict']} | "
                 f"{r['headline']['max_abs_shift_steps']} | {'yes' if c.get('ok') and c.get('same_checkpoints') is not False else ('unchecked' if not c.get('checked') else 'NO')} |")
    for r in summary["sensitivities"]:
        h = r["headline"]
        L += ["", f"## {r['sid']} - {r['name']}", f"{h['verdict']}: {h['reason']}"]
        if r["subjects_only_in_main"]:
            L.append(f"Subjects only in main run ({len(r['subjects_only_in_main'])}): " + ", ".join(r["subjects_only_in_main"]))
        if h["params_not_run_unchanged_by_construction"]:
            L.append("Not run (cannot be affected by this change): " + ", ".join(h["params_not_run_unchanged_by_construction"]))
        L += ["", "| param | target | main | sens | shift |", "|---|---|---|---|---|"]
        for c in h["cells"]:
            f = lambda lv, al: "ALL" if al else ("none" if lv is None or pd.isna(lv) else f"{lv:g}")
            L.append(f"| {c['param']} | {c['target']} | {f(c['tolerated_level_main'], c['is_all_main'])} | "
                     f"{f(c['tolerated_level_sens'], c['is_all_sens'])} | {c['shift_steps']:+d} |")
        for n in h["notes"]:
            L.append(f"- note: {n}")
        if not r["study_check"].get("ok", True):
            L.append(f"- WARNING study check: {json.dumps(r['study_check'], default=str)}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main-run", type=Path, required=True)
    ap.add_argument("--sens", action="append", default=[], metavar="S1=DIR", help="repeatable")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261014)
    a = ap.parse_args(argv)
    main_run = Run(a.main_run)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"main_run": str(a.main_run), "main_vs_spec_phase1": phase1_check(main_run), "sensitivities": []}
    shifts_all, diffs_all, ov_all = [], [], []
    for item in a.sens:
        sid, _, d = item.partition("=")
        if sid not in SENSITIVITIES or not d:
            raise SystemExit(f"--sens expects S1..S6=DIR, got {item!r}")
        sens = Run(Path(d))
        res, shifts = compare_one(sid, main_run, sens, a.bootstrap)
        summary["sensitivities"].append(res)
        shifts_all.append(shifts.assign(sid=sid))
        diffs_all.append(paired_delta_diff(main_run, sens, a.bootstrap, a.seed).assign(sid=sid))
        if (a.main_run / "predictions.csv").exists() and (Path(d) / "predictions.csv").exists():
            ov = query_overlap(a.main_run / "predictions.csv", Path(d) / "predictions.csv").assign(sid=sid)
            ov_all.append(ov); res["query_overlap_mean_jaccard"] = float(ov.jaccard.mean()) if len(ov) else None
    pd.concat(shifts_all).to_csv(a.out_dir / "tolerance_shift_long.csv", index=False) if shifts_all else None
    pd.concat(diffs_all).to_csv(a.out_dir / "paired_delta_diff.csv", index=False) if diffs_all else None
    pd.concat(ov_all).to_csv(a.out_dir / "query_overlap.csv", index=False) if ov_all else None
    (a.out_dir / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = to_markdown(summary)
    (a.out_dir / "sensitivity_report.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
