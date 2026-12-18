#!/usr/bin/env python3
"""P2-PLAN-02: primary sample-size proposal and feasibility inside the screening pool (v1).
Inputs: p2_power_by_hypothesis.csv from p2_plan.py (archived Phase-1 outcomes only) and optionally p2_power_curve_long.csv.
No untouched data, no model, no screening. Writes to a new unique directory."""
import argparse, datetime as dt, hashlib, json, math, os, secrets, sys
import numpy as np, pandas as pd
from scipy.stats import binom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_plan as P


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--power-csv", required=True); ap.add_argument("--curve-csv"); ap.add_argument("--out-root", required=True)
    ap.add_argument("--screening-pool", type=int, default=880); ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--proxy", type=int, nargs=2, default=[101, 116], help="persons reaching the window threshold / persons (archived feasibility v6)")
    ap.add_argument("--multi", type=int, nargs=2, default=[6, 260], help="multi-case persons / persons (Phase 1 + Experiment 1 files)")
    ap.add_argument("--rates", type=float, nargs="*", default=[0.87, 0.80, 0.70, 0.60, 0.52])
    a = ap.parse_args(argv)
    d = pd.read_csv(a.power_csv)
    d["attainable_80pct_in_screening_pool"] = d["N_required_80pct"] <= a.screening_pool
    att = d[d.attainable_80pct_in_screening_pool]
    n_target = int(att.N_required_80pct.max())
    d["status"] = np.where(d.attainable_80pct_in_screening_pool, "POWERED_AT_TARGET", "UNDERPOWERED_PREDECLARED")
    d["N_target"] = n_target
    d["power_normal_at_N_target"] = [P.power_normal(n_target, r.mean_dmae, r.sd_dmae, r.se_phase1, r.k, r.f) for r in d.itertuples()]
    d[f"power_normal_at_{a.screening_pool}"] = [P.power_normal(a.screening_pool, r.mean_dmae, r.sd_dmae, r.se_phase1, r.k, r.f) for r in d.itertuples()]
    d["planning_scenario_vs_margin"] = np.where(d.planning_mean < 1.0, "below +1 mmHg margin (limitation is power)", "at or beyond margin (more N cannot fix)")
    d["inflated_sd"] = d.planning_sd
    if a.curve_csv:
        c = pd.read_csv(a.curve_csv)
        for N in sorted(c.N.unique()):
            m = c[c.N == N].set_index(["target", "param"]).power_simulated
            d[f"power_simulated_at_{int(N)}"] = [m[(r.target, r.param)] for r in d.itertuples()]
    lo_p, hi_p = wilson(*a.proxy); lo_m, hi_m = wilson(*a.multi)
    rate_point = a.proxy[0] / a.proxy[1] - a.multi[0] / a.multi[1]; rate_low = lo_p - hi_m
    rows = []
    for r in sorted(set(a.rates + [round(rate_point, 3), round(rate_low, 3)]), reverse=True):
        scr = math.ceil(n_target / r)
        rows.append({"eligibility_rate": r, "expected_positions_to_screen": scr, "batches_of_%d" % a.batch: math.ceil(scr / a.batch),
                     "fits_in_screening_pool": scr <= a.screening_pool,
                     "P_reach_target_within_pool": float(1 - binom.cdf(n_target - 1, a.screening_pool, r))})
    feas = pd.DataFrame(rows)
    meta = {"version": "p2_target_feasibility/1.0", "N_target": n_target, "hypotheses_setting_target": att.sort_values("N_required_80pct").iloc[-1][["target", "param"]].tolist(),
            "underpowered": d[~d.attainable_80pct_in_screening_pool][["target", "param"]].values.tolist(), "screening_pool": a.screening_pool,
            "break_even_eligibility_rate": n_target / a.screening_pool,
            "eligibility_rate_proxy": {"source": "archived feasibility v6, cohort B, pooled, no reconstruction check", "k_n": a.proxy, "wilson95": [lo_p, hi_p]},
            "multi_case_prevalence": {"k_n": a.multi, "wilson95": [lo_m, hi_m]}, "planning_rate_point": rate_point, "planning_rate_conservative": rate_low,
            "inputs": {"power_csv": [a.power_csv, sha(a.power_csv)], **({"curve_csv": [a.curve_csv, sha(a.curve_csv)]} if a.curve_csv else {})},
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    out = os.path.join(a.out_root, f"p2_target_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    d.to_csv(os.path.join(out, "p2_power_by_hypothesis.csv"), index=False, mode="x")
    feas.to_csv(os.path.join(out, "p2_target_feasibility.csv"), index=False, mode="x")
    with open(os.path.join(out, "p2_target_meta.json"), "x") as f:
        json.dump(meta, f, indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(d[["target", "param", "N_required_80pct", "status", "planning_mean", "inflated_sd", "power_normal_at_N_target", f"power_normal_at_{a.screening_pool}"]].round(3).to_string(index=False))
    print(feas.round(4).to_string(index=False)); print(json.dumps(meta, indent=2)); print("Output:", out)
    return out


if __name__ == "__main__":
    main()
