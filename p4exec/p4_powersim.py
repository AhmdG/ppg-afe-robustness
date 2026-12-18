#!/usr/bin/env python3
"""P4-POWER-01 v1.0: Phase-4 planning simulation for the E5 requirement frontier (step P4-0).

PLANNING, NOT EVIDENCE. Opens no recording. Reads only the locked Stage 3A-R analysis folder
(run_manifest.json SHA-256 a659943d...). Governed by the signed P4-0 planning note, which must
cite this file's SHA-256, be read-only and contain no open [PI: ...] field.

What it does, per N in the N grid and per trial:
  1. draw N subjects with replacement from the 458 Stage 3A-R subjects (one draw shared by all cells),
  2. per cell (target x mode x ladder step 1-6): per-subject dMAE = MAE(step) - MAE(clean), same mode,
  3. subject-level paired bootstrap, multinomial weights, B = 2,000, 95 % percentile interval,
  4. confirmed iff the upper bound < +1.0 mmHg (v3.0 HYPOTHESIS_RULE),
  5. frontier per (target, mode) by the v2.0 scan rule: mild -> severe, stop at the first
     unconfirmed step; frontier = the last step before it (0 if step 1 is unconfirmed).
Scenarios: observed (3A-R per-subject dMAE as is) and pessimistic (every cell shifted at once so
its mean equals its Stage 3A-R upper bound; the shift moves every bootstrap mean by the same
constant, so it is applied to the upper bound directly).
Modes: cf primary, cal descriptive.

  python -I p4_powersim.py validate --pkg-root <package root> --note <signed note> --out-root <runs/p4_planning>
  python -I p4_powersim.py run      --pkg-root <package root> --note <signed note> --out-root <runs/p4_planning>

validate: input and note gates, exact recomputation of the ladder point estimates, one bootstrap on all
458 subjects for comparison, and a timing estimate from 10 trials at the smallest and largest N.
run: the full simulation. Both write a new folder with run_manifest.json and SHA-256 of all outputs.
Console output: counts, power values and timings only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_ID = "P4-POWER-01"
SCRIPT_VERSION = "1.0"

ANALYSIS_DIR = "runs/p3ar_analysis/p3ar_analysis_20261202T083456Z_75a4693f"
ANALYSIS_MANIFEST_SHA256 = "a659943d3a1d103b8f7b75bd5ffe96c7e9fcc0c326960c3bf79afd4ae0585cad"
INPUT_FILES = ("per_subject_metrics.csv", "ladder.csv")
N_SUBJECTS_EXPECTED = 458

SEED = 20261211                       # P4-D7: planning only, never reused
N_GRID = tuple(range(150, 801, 50))   # P4-D7: 150-800, step 50
TRIALS = 1000
B = 2000
PCT_HI = 97.5
MARGIN_MMHG = 1.0
STEPS = (1, 2, 3, 4, 5, 6)
TARGETS = ("SBP", "DBP")
MODES = {"cf": "primary", "cal": "descriptive"}   # P4-D5
SCENARIOS = ("observed", "pessimistic")           # P4-D6
POINT_TOL = 1e-9


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stop(msg: str) -> None:
    print(f"STOP: {msg}", flush=True)
    raise SystemExit(2)


def gate_note(note: Path, script_sha: str) -> str:
    if not note.is_file():
        stop(f"planning note not found: {note}")
    if note.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
        stop("planning note is writable; it must be signed and locked (chmod a-w) before this run")
    text = note.read_text(encoding="utf-8")
    if "[PI:" in text:
        stop("planning note still has an open [PI: ...] field")
    if script_sha not in text:
        stop("planning note does not cite this script's SHA-256")
    return sha(note)


def load_inputs(pkg_root: Path):
    d = pkg_root / ANALYSIS_DIR
    man_p = d / "run_manifest.json"
    if not man_p.is_file() or sha(man_p) != ANALYSIS_MANIFEST_SHA256:
        stop("Stage 3A-R analysis run_manifest.json missing or not the pinned SHA-256")
    man = json.loads(man_p.read_text())
    listed = json.dumps(man.get("outputs_sha256", {}))
    hashes = {}
    for name in INPUT_FILES:
        p = d / name
        if not p.is_file():
            stop(f"{name} missing in the analysis folder")
        h = sha(p)
        if h not in listed:
            stop(f"{name}: SHA-256 not listed in the analysis manifest outputs")
        hashes[name] = h
    psm = pd.read_csv(d / "per_subject_metrics.csv")
    lad = pd.read_csv(d / "ladder.csv")
    return psm, lad, hashes


def build_cells(psm: pd.DataFrame, lad: pd.DataFrame):
    """Per-subject dMAE matrix (subjects x cells) and the cell table, in a fixed order."""
    need = {"cid", "subject", "mae", "mode", "target"}
    if not need <= set(psm.columns):
        stop("per_subject_metrics.csv lacks an expected column")
    need_l = {"target", "mode", "step", "cid", "delta_mae", "delta_lo", "delta_hi"}
    if not need_l <= set(lad.columns):
        stop("ladder.csv lacks an expected column")
    cells, cols, subjects = [], [], None
    for target in TARGETS:
        for mode, role in MODES.items():
            sub = psm[(psm["target"] == target) & (psm["mode"] == mode)]
            wide = sub.pivot(index="subject", columns="cid", values="mae").sort_index()
            if subjects is None:
                subjects = wide.index
            elif not wide.index.equals(subjects):
                stop("subject sets differ between target/mode slices")
            if "clean" not in wide.columns:
                stop("no clean condition in per_subject_metrics.csv")
            for step in STEPS:
                row = lad[(lad["target"] == target) & (lad["mode"] == mode) & (lad["step"] == step)]
                if len(row) != 1:
                    stop(f"ladder.csv: expected one row for {target}/{mode}/step {step}")
                row = row.iloc[0]
                if row["cid"] not in wide.columns:
                    stop(f"ladder cid for {target}/{mode}/step {step} not in per_subject_metrics.csv")
                d = (wide[row["cid"]] - wide["clean"]).to_numpy(dtype=float)
                if not np.all(np.isfinite(d)):
                    stop(f"non-finite per-subject dMAE in {target}/{mode}/step {step}")
                cols.append(d)
                cells.append({"target": target, "mode": mode, "role": role, "step": int(step),
                              "cid": str(row["cid"]), "delta_ladder": float(row["delta_mae"]),
                              "lo_ladder": float(row["delta_lo"]), "hi_ladder": float(row["delta_hi"])})
    if subjects is None or len(subjects) != N_SUBJECTS_EXPECTED:
        stop(f"expected {N_SUBJECTS_EXPECTED} subjects")
    D = np.column_stack(cols)
    cell_df = pd.DataFrame(cells)
    cell_df["delta_recomputed"] = D.mean(axis=0)
    cell_df["abs_diff"] = (cell_df["delta_recomputed"] - cell_df["delta_ladder"]).abs()
    cell_df["pess_shift"] = cell_df["hi_ladder"] - cell_df["delta_ladder"]
    return D, cell_df


def upper_bounds(rng: np.random.Generator, X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float) / n
    return np.percentile(W @ X, PCT_HI, axis=0)


def interval(rng: np.random.Generator, X: np.ndarray):
    n = X.shape[0]
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float) / n
    M = W @ X
    return np.percentile(M, 2.5, axis=0), np.percentile(M, PCT_HI, axis=0)


def frontier(conf: np.ndarray) -> np.ndarray:
    """conf: trials x 6 booleans (steps 1-6 in order) -> frontier step per trial (v2.0 scan rule)."""
    lead = np.cumprod(conf.astype(int), axis=1)
    return lead.sum(axis=1)


def simulate(D: np.ndarray, cell_df: pd.DataFrame, n_grid, trials: int, log=print):
    shift = cell_df["pess_shift"].to_numpy()
    n_pool = D.shape[0]
    power_rows, front_rows = [], []
    groups = cell_df.groupby(["target", "mode"], sort=False).indices
    for N in n_grid:
        t0 = time.time()
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, int(N)])))
        conf = {s: np.zeros((trials, D.shape[1]), dtype=bool) for s in SCENARIOS}
        for t in range(trials):
            X = D[rng.integers(0, n_pool, size=N)]
            ub = upper_bounds(rng, X)
            conf["observed"][t] = ub < MARGIN_MMHG
            conf["pessimistic"][t] = (ub + shift) < MARGIN_MMHG
        for s in SCENARIOS:
            pw = conf[s].mean(axis=0)
            for j, c in cell_df.iterrows():
                power_rows.append({"target": c["target"], "mode": c["mode"], "role": c["role"],
                                   "step": c["step"], "cid": c["cid"], "N": N, "scenario": s,
                                   "power": float(pw[j])})
            for (target, mode), idx in groups.items():
                f = frontier(conf[s][:, idx])
                role = MODES[mode]
                for k in range(0, 7):
                    front_rows.append({"target": target, "mode": mode, "role": role, "N": N, "scenario": s,
                                       "k": k, "p_frontier_eq_k": float(np.mean(f == k)),
                                       "p_frontier_ge_k": float(np.mean(f >= k))})
        log(f"N={N}: {trials} trials done in {time.time() - t0:.0f} s")
    return pd.DataFrame(power_rows), pd.DataFrame(front_rows)


def smallest_n(front: pd.DataFrame, level: float) -> pd.DataFrame:
    """For each (target, mode, scenario, k >= 1): smallest N with P(frontier >= k) >= level, else None."""
    out = []
    for (target, mode, s, k), g in front[front["k"] >= 1].groupby(["target", "mode", "scenario", "k"], sort=False):
        ok = g[g["p_frontier_ge_k"] >= level]["N"]
        out.append({"target": target, "mode": mode, "scenario": s, "k": int(k),
                    f"min_N_for_{level:g}": (int(ok.min()) if len(ok) else None)})
    return pd.DataFrame(out)


def write_outputs(out: Path, files: dict, manifest: dict) -> str:
    for name, obj in files.items():
        p = out / name
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(p, index=False)
        else:
            p.write_text(json.dumps(obj, indent=2) if not isinstance(obj, str) else obj)
    manifest["outputs_sha256"] = {n: sha(out / n) for n in files}
    with open(out / "SHA256SUMS.txt", "x") as f:
        for n, h in manifest["outputs_sha256"].items():
            f.write(f"{h}  {n}\n")
    manifest["outputs_sha256"]["SHA256SUMS.txt"] = sha(out / "SHA256SUMS.txt")
    with open(out / "run_manifest.json", "x") as f:
        json.dump(manifest, f, indent=2)
    return sha(out / "run_manifest.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"{SCRIPT_ID} v{SCRIPT_VERSION}")
    ap.add_argument("mode", choices=("validate", "run"))
    ap.add_argument("--pkg-root", required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args(argv)
    started = time.time()
    script_sha = sha(Path(__file__).resolve())
    note_sha = gate_note(Path(a.note), script_sha)
    psm, lad, in_hashes = load_inputs(Path(a.pkg_root))
    D, cells = build_cells(psm, lad)
    worst = float(cells["abs_diff"].max())
    print(f"{SCRIPT_ID} v{SCRIPT_VERSION} {a.mode}: subjects {D.shape[0]}, cells {D.shape[1]}, "
          f"recordings opened 0", flush=True)
    print(f"gate: recomputed ladder point estimates vs ladder.csv, max |diff| {worst:.1e} "
          f"({'ok' if worst <= POINT_TOL else 'FAIL'})", flush=True)
    if worst > POINT_TOL:
        stop("recomputed ladder point estimates differ from ladder.csv")

    out = Path(a.out_root) / (f"p4_powersim_{a.mode}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                              f"_{secrets.token_hex(4)}")
    out.mkdir(parents=False, exist_ok=False)
    settings = {"seed": SEED, "n_grid": list(N_GRID), "trials": TRIALS, "B": B, "interval": "95 % percentile",
                "margin_mmHg": MARGIN_MMHG, "steps": list(STEPS), "modes": MODES, "scenarios": list(SCENARIOS),
                "frontier_rule": "v2.0 DecisionRules.scan on the joint ladder (P4-D2)",
                "pessimistic": "every cell shifted at once to its Stage 3A-R upper bound (P4-D6)"}
    manifest = {"script": SCRIPT_ID, "version": SCRIPT_VERSION, "mode": a.mode,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "recordings_opened": 0,
                "script_sha256": script_sha, "planning_note_sha256": note_sha,
                "inputs": {"analysis_dir": ANALYSIS_DIR, "analysis_manifest_sha256": ANALYSIS_MANIFEST_SHA256,
                           **{f"{n}_sha256": h for n, h in in_hashes.items()}},
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
                "settings": settings}

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, 0])))
    lo, hi = interval(rng, D)
    cells["lo_sim_full"], cells["hi_sim_full"] = lo, hi
    cells["hi_diff"] = cells["hi_sim_full"] - cells["hi_ladder"]
    print(f"full-cohort bootstrap (own draws) vs ladder.csv upper bounds: max |diff| "
          f"{float(cells['hi_diff'].abs().max()):.3f} mmHg (reported, not a gate)", flush=True)

    if a.mode == "validate":
        timing = {}
        for N in (min(N_GRID), max(N_GRID)):
            t0 = time.time()
            simulate(D, cells, [N], 10, log=lambda *_: None)
            timing[N] = (time.time() - t0) / 10
        est = sum(TRIALS * timing[min(N_GRID)] + (TRIALS * (timing[max(N_GRID)] - timing[min(N_GRID)])
                                                  * (N - min(N_GRID)) / (max(N_GRID) - min(N_GRID)))
                  for N in N_GRID)
        print(f"timing: {timing[min(N_GRID)]:.2f} s/trial at N={min(N_GRID)}, {timing[max(N_GRID)]:.2f} s/trial "
              f"at N={max(N_GRID)}; full run estimate {est / 60:.0f} min", flush=True)
        manifest.update({"timing_s_per_trial": {str(k): v for k, v in timing.items()},
                         "full_run_estimate_min": est / 60})
        files = {"validation.csv": cells, "settings.json": settings}
    else:
        power, front = simulate(D, cells, N_GRID, TRIALS, log=lambda m: print(m, flush=True))
        summary = smallest_n(front, 0.8).merge(smallest_n(front, 0.9), on=["target", "mode", "scenario", "k"])
        files = {"validation.csv": cells, "settings.json": settings, "power_by_cell.csv": power,
                 "frontier.csv": front, "frontier_min_n.csv": summary}
        prim = summary[summary["mode"] == "cf"]
        print("calibration-free (primary): smallest N with P(frontier >= k) >= 0.8 / 0.9", flush=True)
        fmt = lambda v: f"not reached by {max(N_GRID)}" if pd.isna(v) else str(int(v))
        for _, r in prim.iterrows():
            print(f"  {r['target']} {r['scenario']:11s} k={r['k']}: {fmt(r['min_N_for_0.8'])} / "
                  f"{fmt(r['min_N_for_0.9'])}", flush=True)
    manifest.update({"runtime_s": round(time.time() - started, 1), "outcome": "ok", "exit_code": 0})
    msha = write_outputs(out, files, manifest)
    print(f"written: {out}\nrun_manifest.json sha256: {msha}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
