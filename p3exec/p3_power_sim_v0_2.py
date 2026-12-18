#!/usr/bin/env python3
"""
P3-POWER-01 v0.2 (draft, planning only) -- Phase-3 power simulation for the
PulseDB/VitalDB AFE-degradation study.

Two sub-commands, each writing a NEW folder <out-root>/p3_<step>_<UTC>_<8hex>
with run_manifest.json (inputs, settings, SHA-256 of every output).  Nothing is
overwritten.  No recording is opened: inputs are signed Phase-2 analysis tables.

  probe     Lists CSV files under the given folders (depth <= 3) and prints, per
            file: row count, column names, distinct-value COUNTS per column, and
            distinct VALUES only for condition-type columns (cid, mode, target,
            ...).  Path components or file names that contain a run of >= 3
            digits are redacted (run-folder names of the form
            p2_<step>_<YYYYMMDDTHHMMSSZ>_<8hex> are kept).  No subject value is
            printed.

  simulate  Resamples cohorts of size N from the 458 Phase-2 subjects (paired
            per-subject dMAE, all cells jointly so their correlation is kept),
            applies the Phase-2 test (multinomial subject bootstrap, B reps,
            95 % percentile upper bound < margin) and reports per-cell and
            per-family power, for an observed and a pessimistic scenario
            (dMAE shifted so its mean equals the Phase-2 upper bound).  It also
            reports the probability of reaching N eligible within the screening
            ceiling.  Prints aggregates only.

Python: python (numpy 2.2.3), stdlib otherwise.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSION = "P3-POWER-01 v0.2"
VALUE_COLUMNS = {"cid", "param", "level", "mode", "target", "condition", "sk", "sens",
                 "sensitivity", "analysis", "variant", "filter_order", "setting", "run_label"}
RUN_DIR_RE = re.compile(r"^p\d_[a-z0-9_]+_\d{8}T\d{6}Z_[0-9a-f]{8}$")
DIGITS_RE = re.compile(r"\d{3,}")


# --------------------------------------------------------------------------- helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_out_dir(root: Path, step: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / f"p3_{step}_{stamp}_{secrets.token_hex(4)}"
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)          # never reuse or overwrite a folder
    return out


def write_manifest(out: Path, step: str, inputs: dict, settings: dict, status: str) -> None:
    outputs = {p.name: sha256_file(p) for p in sorted(out.iterdir())
               if p.is_file() and p.name != "run_manifest.json"}
    man = {
        "version": VERSION, "step": step,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "recordings_opened": 0,
        "inputs_sha256": inputs, "settings": settings,
        "outputs_sha256": outputs, "status": status,
    }
    p = out / "run_manifest.json"
    with open(p, "x") as f:
        json.dump(man, f, indent=2)
    print(f"\nwritten: {out}\nrun_manifest.json sha256: {sha256_file(p)}")


def safe_rel(path: Path, base: Path) -> tuple[str, bool]:
    parts = path.relative_to(base).parts
    shown, redacted = [], False
    for comp in parts:
        stem = comp.rsplit(".", 1)[0] if comp == parts[-1] else comp
        if DIGITS_RE.search(stem) and not RUN_DIR_RE.match(comp):
            shown.append("<redacted>")
            redacted = True
        else:
            shown.append(comp)
    return "/".join(shown), redacted


# --------------------------------------------------------------------------- probe
def probe(args) -> int:
    dirs = [Path(d).resolve() for d in args.dirs]
    for d in dirs:
        if not d.is_dir():
            print(f"ERROR: not a folder: {d}")
            return 2
    out = new_out_dir(Path(args.out_root), "probe")
    lines, inputs = [], {}
    for base in dirs:
        lines.append(f"=== {base.name}")
        ext_counts = defaultdict(int)
        redacted_sigs = defaultdict(int)
        for root, subdirs, files in os.walk(base):
            depth = len(Path(root).relative_to(base).parts)
            if depth >= args.max_depth:
                subdirs[:] = []
            subdirs.sort()
            for fn in sorted(files):
                p = Path(root) / fn
                ext_counts[p.suffix.lower() or "<none>"] += 1
                if p.suffix.lower() != ".csv":
                    continue
                rel, red = safe_rel(p, base)
                with open(p, newline="") as f:
                    rd = csv.reader(f)
                    header = next(rd, [])
                    distinct = [set() for _ in header]
                    n = 0
                    for row in rd:
                        n += 1
                        for i, v in enumerate(row[:len(header)]):
                            if len(distinct[i]) <= 5000:
                                distinct[i].add(v)
                if red:
                    redacted_sigs[(tuple(header), n)] += 1
                    continue
                inputs[f"{base.name}/{rel}"] = sha256_file(p)
                lines.append(f"--- {rel}  rows={n}")
                for i, col in enumerate(header):
                    k = len(distinct[i])
                    kd = f">{5000}" if k > 5000 else str(k)
                    if col.strip().lower() in VALUE_COLUMNS and k <= 80:
                        vals = ", ".join(sorted(distinct[i]))
                        lines.append(f"    {col}: {kd} distinct: {vals}")
                    else:
                        lines.append(f"    {col}: {kd} distinct")
        for (hdr, n), c in sorted(redacted_sigs.items()):
            lines.append(f"--- {c} redacted csv file(s), rows={n} each, columns: {', '.join(hdr)}")
        lines.append("file types: " + ", ".join(f"{e}={c}" for e, c in sorted(ext_counts.items())))
    text = "\n".join(lines) + "\n"
    (out / "probe.txt").write_text(text)
    print(text, end="")
    write_manifest(out, "probe", inputs, {"dirs": [str(d) for d in dirs], "max_depth": args.max_depth}, "OK")
    return 0


# --------------------------------------------------------------------------- simulate
def load_input(spec: dict) -> dict:
    """Return {(subject, cid, mode, target): mae}; values stay in memory only."""
    need = ["subject_col", "cid_col", "mode_col", "target_col", "mae_col"]
    filt = spec.get("filter", {})
    data = {}
    for path in input_paths(spec):
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            missing = [spec[k] for k in need if spec[k] not in rd.fieldnames] + \
                      [c for c in filt if c not in rd.fieldnames]
            if missing:
                raise SystemExit(f"ERROR: columns missing in {Path(path).name}: {missing}")
            for row in rd:
                if any(row[c] != v for c, v in filt.items()):
                    continue
                key = (row[spec["subject_col"]], row[spec["cid_col"]], row[spec["mode_col"]], row[spec["target_col"]])
                if key in data:
                    raise SystemExit("ERROR: duplicate (subject, cid, mode, target) rows across the files of "
                                     "one input; add a filter in the config")
                data[key] = float(row[spec["mae_col"]])
    return data


def input_paths(spec: dict) -> list[str]:
    """'path' may be one file or a list (e.g. a pilot run plus its continuation).
    Alternatively 'run_dir' + 'file' (+ 'search_root'): the run folder is found by
    name under search_root (depth <= 5) and must be unique."""
    if "path" in spec:
        p = spec["path"]
        return [p] if isinstance(p, str) else list(p)
    root = Path(spec["search_root"])
    hits = []
    for r, d, _ in os.walk(root):
        if len(Path(r).relative_to(root).parts) >= 5:
            d[:] = []
        hits += [Path(r) / x for x in d if x == spec["run_dir"]]
    if len(hits) != 1:
        raise SystemExit(f"ERROR: found {len(hits)} folders named {spec['run_dir']} under {root}")
    f = hits[0] / spec["file"]
    if not f.is_file():
        raise SystemExit(f"ERROR: missing {spec['file']} in {spec['run_dir']}")
    return [str(f)]


def boot_ub(D: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Percentile 97.5 of bootstrap means, multinomial subject weights. D: n x K."""
    n = D.shape[0]
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=B)          # B x n
    means = (W @ D) / n                                           # B x K
    return np.percentile(means, 97.5, axis=0)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Bin(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k, n + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def cp_lower(x: int, n: int, alpha: float = 0.05) -> float:
    lo, hi = 0.0, x / n
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_sf(x, n, mid) < alpha / 2:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(args) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    inputs_hash = {"config": sha256_file(cfg_path)}
    tables = {}
    for name, spec in cfg["inputs"].items():
        tables[name] = load_input(spec)
        for i, p in enumerate(input_paths(spec)):
            inputs_hash[f"{name}[{i}] {p}"] = sha256_file(Path(p))

    clean = cfg["clean_cid"]
    cells = cfg["cells"]
    per_cell = []
    for c in cells:
        t = tables[c["input"]]
        subs = {k[0] for k in t if k[1:] == (c["cid"], c["mode"], c["target"])}
        subs &= {k[0] for k in t if k[1:] == (clean, c["mode"], c["target"])}
        per_cell.append(subs)
    common = sorted(set.intersection(*per_cell))
    exp_n = cfg["expected_n_subjects"]
    counts = [len(s) for s in per_cell]
    if len(common) != exp_n or any(k != exp_n for k in counts):
        raise SystemExit(f"ERROR: subjects per cell {counts}, common {len(common)}, expected {exp_n}")

    D = np.empty((exp_n, len(cells)))
    for j, c in enumerate(cells):
        t = tables[c["input"]]
        D[:, j] = [t[(s, c["cid"], c["mode"], c["target"])] - t[(s, clean, c["mode"], c["target"])]
                   for s in common]
    del tables, common

    B, sims, margin = int(cfg["bootstrap_B"]), int(cfg["sims"]), float(cfg["margin"])
    rng = np.random.default_rng(int(cfg["seed"]))
    mean_full = D.mean(axis=0)
    ub_full = boot_ub(D, B, rng)
    scen = {"observed": D, "pessimistic": D + (ub_full - mean_full)}

    out = new_out_dir(Path(args.out_root), "powersim")
    ids = [c["id"] for c in cells]
    with open(out / "validation.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "input", "cid", "mode", "target", "n_subjects", "delta_mae", "boot_ub95"])
        for j, c in enumerate(cells):
            w.writerow([c["id"], c["input"], c["cid"], c["mode"], c["target"], exp_n,
                        f"{mean_full[j]:.4f}", f"{ub_full[j]:.4f}"])

    rows_cell, rows_fam, joint = [], [], {}
    for sname, Dm in scen.items():
        for N in cfg["n_grid"]:
            ok = np.zeros((sims, len(cells)), dtype=bool)
            ub_sum = np.zeros(len(cells))
            for s in range(sims):
                idx = rng.integers(0, exp_n, size=N)
                ub = boot_ub(Dm[idx], B, rng)
                ok[s] = ub < margin
                ub_sum += ub
            for j, c in enumerate(cells):
                rows_cell.append([c["id"], sname, N, f"{ok[:, j].mean():.4f}", f"{ub_sum[j] / sims:.4f}"])
            for fam, members in cfg["families"].items():
                cols = [ids.index(m) for m in members]
                jp = ok[:, cols].all(axis=1).mean()          # share of trials with EVERY cell confirmed
                joint[(fam, sname, N)] = jp
                rows_fam.append([fam, len(members), sname, N, f"{jp:.4f}"])

    with open(out / "power_by_cell.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "scenario", "N_eligible", "power", "mean_ub95"])
        w.writerows(rows_cell)
    with open(out / "power_by_family.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n_cells", "scenario", "N_eligible", "joint_power"])
        w.writerows(rows_fam)

    el, cl, pool = cfg["eligibility"]["eligible"], cfg["eligibility"]["classified"], cfg["pool"]
    p_pt, p_lo = el / cl, cp_lower(el, cl)
    rows_r = [[N, pool, f"{p_pt:.4f}", f"{binom_sf(N, pool, p_pt):.4f}",
               f"{p_lo:.4f}", f"{binom_sf(N, pool, p_lo):.4f}"] for N in cfg["n_grid"]]
    with open(out / "reachability.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N_eligible", "pool", "p_elig", "P_reach", "p_elig_CP_lower95", "P_reach_at_lower"])
        w.writerows(rows_r)

    # smallest N on the grid reaching each target joint power, and whether it is reachable
    ceiling = int(cfg["ceiling_eligible"])
    rows_n = []
    for fam, members in cfg["families"].items():
        for sname in scen:
            for tp in cfg["target_powers"]:
                hit = [N for N in sorted(cfg["n_grid"]) if joint[(fam, sname, N)] >= tp]
                if hit:
                    N = hit[0]
                    rows_n.append([fam, len(members), sname, tp, N, "yes" if N <= ceiling else "no",
                                   f"{binom_sf(N, pool, p_pt):.4f}", f"{binom_sf(N, pool, p_lo):.4f}"])
                else:
                    rows_n.append([fam, len(members), sname, tp, f">{max(cfg['n_grid'])}", "no", "", ""])
    with open(out / "n_needed.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n_cells", "scenario", "target_joint_power", "N_needed_on_grid",
                    f"N_le_{ceiling}", "P_reach_p_elig", "P_reach_p_lower95"])
        w.writerows(rows_n)

    for fn in ("validation.csv", "power_by_cell.csv", "power_by_family.csv", "reachability.csv", "n_needed.csv"):
        print(f"\n## {fn}\n" + (out / fn).read_text(), end="")
    write_manifest(out, "powersim", inputs_hash,
                   {k: cfg[k] for k in ("clean_cid", "n_grid", "pool", "eligibility", "margin",
                                        "bootstrap_B", "sims", "seed", "seed_note", "expected_n_subjects",
                                        "families", "target_powers", "ceiling_eligible", "subset_rationale")}
                   | {"cells": cells, "percentile_method": "numpy default (linear)"}, "OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--max-depth", type=int, default=3)
    s = sub.add_parser("simulate")
    s.add_argument("--config", required=True)
    s.add_argument("--out-root", required=True)
    a = ap.parse_args()
    return probe(a) if a.cmd == "probe" else simulate(a)


if __name__ == "__main__":
    sys.exit(main())
