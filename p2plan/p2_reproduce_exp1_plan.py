#!/usr/bin/env python3
"""P2-PLAN-01 method-reproduction check: re-run the EXISTING Experiment 1 planning simulation on the archived Phase-1
predictions and compare with the archived planning result (runs/exp1/plan_phase1_N101.csv). Torch-free; read-only; writes
only to a new unique directory. Uses frozen code (experiments/exp1_fs20.py) unchanged."""
import argparse, datetime as dt, importlib, os, secrets, sys
sys.dont_write_bytecode = True
import pandas as pd, yaml

ap = argparse.ArgumentParser()
ap.add_argument("--pkg-root", required=True); ap.add_argument("--out-root", required=True)
ap.add_argument("--phase1-predictions", required=True, help="e.g. runs/e2b/predictions.csv (as used by `exp1_fs20 plan`)")
ap.add_argument("--archived", required=True, help="runs/exp1/plan_phase1_N101.csv")
ap.add_argument("--outer", type=int, default=300); ap.add_argument("--inner", type=int, default=1000)
a = ap.parse_args()
pkg = os.path.abspath(a.pkg_root); sys.path.insert(0, os.path.dirname(pkg))
E = importlib.import_module(f"{os.path.basename(pkg)}.experiments.exp1_fs20")
proto = yaml.safe_load(open(os.path.join(pkg, "config", "exp1_protocol.yaml")))
df = E.plan_from_tables(E.load_phase1_tables(a.phase1_predictions), proto, [101], a.outer, a.inner, [0.0, 1.0, 2.0], proto["sample_size"]["planning_seed"])
arch = pd.read_csv(a.archived)
cols = ["k_se", "N", "P_PASS", "P_BEYOND LIMIT", "P_INCONCLUSIVE"]
m = df[cols].merge(arch[cols], on=["k_se", "N"], suffixes=("_rerun", "_archived"))
m["identical"] = (m["P_PASS_rerun"] - m["P_PASS_archived"]).abs() < 1e-12
out = os.path.join(a.out_root, f"p2_reproduce_exp1_plan_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
os.makedirs(out, exist_ok=False); m.to_csv(os.path.join(out, "reproduction.csv"), index=False, mode="x")
print(m.round(4).to_string(index=False)); print("all identical:", bool(m["identical"].all()), "\nOutput:", out)
