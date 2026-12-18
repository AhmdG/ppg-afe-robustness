#!/usr/bin/env python3
"""P2-PLAN-01 sample-size planning for the twelve Phase-2 hypotheses (versioned planning code, v1).

Reads ONLY archived Phase-1 outcomes (either the per-subject metrics CSV or the summary produced by
data_gate06_phase1_inputs.py) plus the specification and study config. Never touches new-cohort data.

Frozen planning assumptions (decision register D8): power 0.80 per hypothesis, shift k = 1 Phase-1 SE (unfavourable),
SD inflation f = 1.25, 95% percentile interval (97.5th percentile of the bootstrap means must be < +1.0 mmHg),
inner bootstrap 2000 repetitions (specification), bootstrap seed 20261014.
"""
import argparse, ast, datetime as dt, hashlib, json, os, secrets
import numpy as np
import pandas as pd
from scipy.stats import norm

VERSION = "p2_plan/1.0"
LIMIT = 1.0
Z975 = float(norm.ppf(0.975))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cid(p, lv):
    return f"{p}={lv:g}"


def hypotheses(spec_path, grids):
    """The 12 hypotheses H_{p,t} from PHASE1_TOLERATED_AT_1MMHG in the specification; 'ALL' = most severe grid level."""
    tree = ast.parse(open(spec_path, encoding="utf-8").read())
    tol = None
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "PHASE1_TOLERATED_AT_1MMHG" for t in n.targets):
            tol = ast.literal_eval(n.value)
    if tol is None:
        raise SystemExit("PHASE1_TOLERATED_AT_1MMHG not found in the specification")
    out = []
    for t in ("SBP", "DBP"):
        for p, lv in tol[t].items():
            out.append({"target": t, "param": p, "spec_level": lv, "level": float(grids[p][-1] if lv == "ALL" else lv)})
    assert len(out) == 12
    return out


def closed_form_N(mu, sd, se, k, f, power):
    m = LIMIT - (mu + k * se)
    return float("inf") if m <= 0 else float(np.ceil(((Z975 + norm.ppf(power)) * sd * f / m) ** 2))


def power_normal(N, mu, sd, se, k, f):
    m = LIMIT - (mu + k * se)
    return float(norm.cdf(m * np.sqrt(N) / (sd * f) - Z975)) if m > 0 else float(norm.cdf(m * np.sqrt(N) / (sd * f) - Z975))


def boot_se(X, B, seed):
    n = X.shape[0]
    W = np.random.Generator(np.random.PCG64(seed)).multinomial(n, np.full(n, 1.0 / n), size=B)
    return (W @ X / n).std(axis=0)


def transform(X, k, f, se):
    mu = X.mean(axis=0)
    return (mu + k * se) + f * (X - mu)


def simulate(X, N_grid, outer, inner, seed):
    """P(97.5th percentile of subject-bootstrap means < LIMIT) per hypothesis; subjects resampled JOINTLY across hypotheses."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n, H = X.shape
    out = {}
    for N in N_grid:
        hits = np.zeros(H)
        for _ in range(outer):
            x = X[rng.integers(0, n, N)]
            W = rng.multinomial(N, np.full(N, 1.0 / N), size=inner)
            hits += (np.percentile(W @ x / N, 97.5, axis=0) < LIMIT)
        out[N] = hits / outer
    return out


def load_per_subject(path, hyps, mode="cf"):
    d = pd.read_csv(path, usecols=["cid", "subject", "mae", "mode", "target"])
    d = d[d["mode"] == mode]
    cols, names = [], []
    piv = {t: d[d.target == t].pivot(index="subject", columns="cid", values="mae") for t in ("SBP", "DBP")}
    subs = sorted(set(piv["SBP"].index) & set(piv["DBP"].index))
    for h in hyps:
        P = piv[h["target"]].loc[subs]
        cols.append((P[cid(h["param"], h["level"])] - P["clean"]).to_numpy())
        names.append(f"{h['target']}_{h['param']}")
    return np.column_stack(cols), names, subs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--study", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--per-subject"); g.add_argument("--from-inputs")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--k", type=float, default=1.0); ap.add_argument("--f", type=float, default=1.25)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--inner", type=int, default=2000); ap.add_argument("--boot-seed", type=int, default=20261014)
    ap.add_argument("--simulate", action="store_true"); ap.add_argument("--outer", type=int, default=300)
    ap.add_argument("--n-grid", type=int, nargs="*", default=[200, 400, 600, 880, 1100, 1400])
    ap.add_argument("--screening-pool", type=int, default=880); ap.add_argument("--candidate-pool", type=int, default=1380)
    ap.add_argument("--rates", type=float, nargs="*", default=[1.0, 0.8, 0.6, 0.4])
    ap.add_argument("--sim-seed", type=int, default=20261116)
    a = ap.parse_args(argv)
    import yaml
    grids = yaml.safe_load(open(a.study))["grids"]
    H = hypotheses(a.spec, grids)
    inputs = {"spec": [a.spec, sha256_file(a.spec)], "study": [a.study, sha256_file(a.study)]}
    X = None
    if a.per_subject:
        X, names, subs = load_per_subject(a.per_subject, H)
        inputs["per_subject"] = [a.per_subject, sha256_file(a.per_subject)]
        n = X.shape[0]; mu = X.mean(0); sd = X.std(0, ddof=1); se = boot_se(X, a.inner, a.boot_seed)
        se_kind = f"bootstrap SD of the mean ({a.inner} reps, seed {a.boot_seed}, multinomial weights)"
    else:
        d = pd.read_csv(a.from_inputs); d = d[d.role == "hypothesis"]
        inputs["phase1_inputs"] = [a.from_inputs, sha256_file(a.from_inputs)]
        key = {(r.target, r.param): r for r in d.itertuples()}
        rows = [key[(h["target"], h["param"])] for h in H]
        n = int(rows[0].n_subjects); mu = np.array([r.mean_dmae for r in rows]); sd = np.array([r.sd_subject_dmae for r in rows])
        se = np.array([r.se for r in rows]); se_kind = "analytic SD/sqrt(n) from the archived summary"
    recs = []
    for i, h in enumerate(H):
        N80 = closed_form_N(mu[i], sd[i], se[i], a.k, a.f, a.power)
        r = {**h, "n_phase1": n, "mean_dmae": mu[i], "sd_dmae": sd[i], "se_phase1": se[i], "k": a.k, "f": a.f,
             "planning_mean": mu[i] + a.k * se[i], "planning_sd": sd[i] * a.f, "margin_to_1mmHg": LIMIT - (mu[i] + a.k * se[i]),
             "N_required_80pct": N80, "feasible_in_screening_pool_if_all_eligible": bool(N80 <= a.screening_pool),
             "feasible_in_candidate_pool_if_all_eligible": bool(N80 <= a.candidate_pool),
             "min_eligibility_rate_for_screening_pool": (N80 / a.screening_pool) if np.isfinite(N80) else float("inf")}
        for p in a.rates:
            r[f"power_at_{int(round(a.screening_pool * p))}_eligible"] = power_normal(int(round(a.screening_pool * p)), mu[i], sd[i], se[i], a.k, a.f)
        recs.append(r)
    df = pd.DataFrame(recs)
    long = []
    if a.simulate:
        if X is None:
            raise SystemExit("--simulate needs --per-subject")
        Xs = transform(X, a.k, a.f, se)
        sim = simulate(Xs, a.n_grid, a.outer, a.inner, a.sim_seed)
        for N, pr in sim.items():
            for i, h in enumerate(H):
                long.append({"target": h["target"], "param": h["param"], "N": N, "power_simulated": pr[i],
                             "power_normal_approx": power_normal(N, mu[i], sd[i], se[i], a.k, a.f), "outer": a.outer, "inner": a.inner})
    out = os.path.join(a.out_root, f"p2_plan_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}")
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, "p2_power_by_hypothesis.csv"), "x") as f:
        df.to_csv(f, index=False)
    if long:
        with open(os.path.join(out, "p2_power_curve_long.csv"), "x") as f:
            pd.DataFrame(long).to_csv(f, index=False)
    meta = {"version": VERSION, "inputs": inputs, "se_definition": se_kind, "assumptions": {"k": a.k, "f": a.f, "power": a.power, "inner": a.inner,
            "boot_seed": a.boot_seed, "sim_seed": a.sim_seed if a.simulate else None, "outer": a.outer if a.simulate else None},
            "max_N_required": float(df.N_required_80pct.max()), "hypotheses_exceeding_screening_pool": df[~df.feasible_in_screening_pool_if_all_eligible][["target", "param"]].values.tolist(),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(os.path.join(out, "p2_plan_meta.json"), "x") as f:
        json.dump(meta, f, indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df[["target", "param", "level", "mean_dmae", "sd_dmae", "se_phase1", "margin_to_1mmHg", "N_required_80pct", "min_eligibility_rate_for_screening_pool"]].round(3).to_string(index=False))
    print(json.dumps(meta, indent=2)); print("Output:", out)
    return out


if __name__ == "__main__":
    main()
