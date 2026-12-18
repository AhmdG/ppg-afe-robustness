"""Metrics for the AFE/BP study (spec v1.0 section 4). Torch-free; operates on predictions.csv.

  * calibration-free (cf):  yhat
  * one-point calibrated (cal): yhat + (y_cal - yhat_cal)   [same theta for cal and query]
  * per-subject metrics first, then subject-macro mean (subjects equally weighted)
  * noise realizations are averaged WITHIN subject before aggregation
  * CIs: subject-level bootstrap (paired: one set of resampled subjects for every condition)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

TARGETS = ("SBP", "DBP")
MODES = ("cf", "cal")


def available_modes(ev: pd.DataFrame) -> list[str]:
    return ["cf", "cal"] + (["cal_rep"] if "SBP_cal_rep" in ev.columns else [])


def eval_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Query rows with cf / cal (spec: earliest segment) and, if present, cal_rep (oracle
    representative segment) predictions. A calibrated value is NaN if that cal window failed."""
    q = pred[pred.role == "query"]
    for role, suf in (("cal", "_c"), ("cal_rep", "_r")):
        c = pred[pred.role == role]
        if c.empty:
            continue
        c = c[["cid", "rep", "subject"] + [f"{t}_{k}" for t in TARGETS for k in ("true", "hat")]]
        c = c.rename(columns={x: x + suf for x in c.columns if x.endswith(("_true", "_hat"))})
        q = q.merge(c, on=["cid", "rep", "subject"], how="left", validate="many_to_one")
    q = q.copy()
    for t in TARGETS:
        q[f"{t}_cf"] = q[f"{t}_hat"]
        q[f"{t}_cal"] = q[f"{t}_hat"] + (q[f"{t}_true_c"] - q[f"{t}_hat_c"])
        if f"{t}_true_r" in q.columns:
            q[f"{t}_cal_rep"] = q[f"{t}_hat"] + (q[f"{t}_true_r"] - q[f"{t}_hat_r"])
    return q


def cond_meta(pred: pd.DataFrame) -> pd.DataFrame:
    """cid -> param, level, in order of first appearance (= mild -> severe within a parameter)."""
    return pred[["cid", "param", "level"]].drop_duplicates("cid").reset_index(drop=True)


def _pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def per_subject(ev: pd.DataFrame) -> pd.DataFrame:
    """Long table: cid, subject, mode, target, mae, rmse, bias, pearson, n (rep-averaged)."""
    out = []
    keys = ["cid", "rep", "subject"]
    for t in TARGETS:
        for m in available_modes(ev):
            e = ev[f"{t}_{m}"] - ev[f"{t}_true"]
            tmp = ev[keys].assign(ae=e.abs(), se=e ** 2, e=e, n=e.notna().astype(int))
            tmp["aec"] = (tmp.e - tmp.groupby(keys, sort=False)["e"].transform("mean")).abs()   # bias-free error
            g = tmp.groupby(keys, sort=False).agg(mae=("ae", "mean"), mse=("se", "mean"), mae_c=("aec", "mean"),
                                                  bias=("e", "mean"), n=("n", "sum")).reset_index()
            if m == "cf":
                pr = ev.groupby(keys, sort=False)[[f"{t}_hat", f"{t}_true"]].apply(
                    lambda d: _pearson(d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float))
                ).rename("pearson").reset_index()
                sd = ev.groupby(keys, sort=False)[f"{t}_hat"].std().rename("pred_std").reset_index()
                pr = pr.merge(sd, on=keys)
            g = g.merge(pr, on=keys)             # offsets do not change Pearson / spread: reuse the cf values
            g = g.groupby(["cid", "subject"], sort=False).agg(
                mae=("mae", "mean"), mse=("mse", "mean"), mae_c=("mae_c", "mean"), bias=("bias", "mean"),
                pearson=("pearson", "mean"), pred_std=("pred_std", "mean"), n=("n", "mean")).reset_index()
            g["rmse"] = np.sqrt(g.pop("mse"))
            g["mode"], g["target"] = m, t
            out.append(g)
    return pd.concat(out, ignore_index=True)


def _boot(M: np.ndarray, base: int, B: int, seed: int):
    """M: subjects x conditions (NaN allowed). Returns macro CI and paired delta-vs-base CI."""
    S = M.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(float)
    def wmean(X):
        v = ~np.isnan(X)
        den = W @ v.astype(float)
        return (W @ np.where(v, X, 0.0)) / np.where(den > 0, den, np.nan)
    D = M - M[:, [base]]
    mac, dlt = wmean(M), wmean(D)
    q = lambda X: np.nanpercentile(X, [2.5, 97.5], axis=0)
    return q(mac), q(dlt), np.nanmean(M, axis=0), np.nanmean(D, axis=0)


def macro_table(ps: pd.DataFrame, meta: pd.DataFrame, B: int = 2000, seed: int = 20261014) -> pd.DataFrame:
    order = list(meta.cid)
    base = order.index("clean")
    rows = []
    for t in TARGETS:
        for m in [x for x in dict.fromkeys(ps["mode"])]:
            sub = ps[(ps["mode"] == m) & (ps.target == t)]
            piv = {k: sub.pivot(index="subject", columns="cid", values=k).reindex(columns=order)
                   for k in ("mae", "rmse", "bias", "pearson", "pred_std", "mae_c")}
            M = piv["mae"].to_numpy(float)
            ci_m, ci_d, pt_m, pt_d = _boot(M, base, B, seed)
            _, ci_p, _, pt_p = _boot(piv["pearson"].to_numpy(float), base, B, seed)
            ci_cm, ci_c, pt_cm, pt_c = _boot(piv["mae_c"].to_numpy(float), base, B, seed)
            for j, cid in enumerate(order):
                rows.append(dict(
                    cid=cid, param=meta.param[j], level=meta.level[j], mode=m, target=t,
                    mae=pt_m[j], mae_lo=ci_m[0, j], mae_hi=ci_m[1, j],
                    delta_mae=pt_d[j], delta_lo=ci_d[0, j], delta_hi=ci_d[1, j],
                    rmse=np.nanmean(piv["rmse"].iloc[:, j]), bias=np.nanmean(piv["bias"].iloc[:, j]),
                    pearson=np.nanmean(piv["pearson"].iloc[:, j]),
                    delta_pearson=pt_p[j], dpearson_lo=ci_p[0, j], dpearson_hi=ci_p[1, j],
                    pred_std=np.nanmean(piv["pred_std"].iloc[:, j]),
                    mae_centered=pt_cm[j], delta_centered=pt_c[j], dcentered_lo=ci_c[0, j], dcentered_hi=ci_c[1, j],
                    n_subjects=int(np.isfinite(M[:, j]).sum())))
    return pd.DataFrame(rows)


def tolerance_table(macro: pd.DataFrame, thresholds=(0.5, 1.0, 2.0)) -> pd.DataFrame:
    """Per parameter/mode/target/threshold: the most severe grid level whose degradation stays
    below the threshold (scanning mild -> severe, stopping at the first violation).
    'point' uses the macro delta; 'conservative' requires the 95 % CI upper bound < threshold;
    'centered' uses the bias-free delta (per-subject mean error removed), immune to mean shifts."""
    rows = []
    for (p, m, t), g in macro[macro.param != "clean"].groupby(["param", "mode", "target"], sort=False):
        lv, d, dh = list(g.level), g.delta_mae.to_numpy(), g.delta_hi.to_numpy()
        dc = g.delta_centered.to_numpy()
        for thr in thresholds:
            for rule, x in (("point", d), ("conservative", dh), ("centered", dc)):
                viol = ~(x < thr)                       # NaN counts as violation
                first = int(np.argmax(viol)) if viol.any() else None
                tol = lv[-1] if first is None else (None if first == 0 else lv[first - 1])
                rows.append(dict(param=p, mode=m, target=t, threshold_mmHg=thr, rule=rule,
                                 tolerated_level=tol, first_violating_level=None if first is None else lv[first],
                                 non_monotone=bool(first is not None and (~viol[first:]).any())))
    return pd.DataFrame(rows)


def failures_by_condition(pred: pd.DataFrame) -> pd.DataFrame:
    g = pred.assign(failed=pred.SBP_hat.isna()).groupby("cid", sort=False).agg(
        n=("failed", "size"), n_failed=("failed", "sum")).reset_index()
    g["frac_failed"] = g.n_failed / g.n
    return g


def e0_diagnostics(ev: pd.DataFrame, ps: pd.DataFrame) -> dict:
    """E0/E1 sanity: is the frozen model better than trivial baselines on this (OOD?) data?"""
    c = ev[ev.cid == "clean"]
    out = {"n_subjects": int(c.subject.nunique()), "n_query_segments": int(len(c))}
    for t in TARGETS:
        const = float(np.nanmedian(c[f"{t}_true"]))
        base_const = (c[f"{t}_true"] - const).abs().groupby(c.subject).mean().mean()
        base_callabel = (c[f"{t}_true"] - c[f"{t}_true_c"]).abs().groupby(c.subject).mean().mean()
        g = lambda m, k: float(ps[(ps.cid == "clean") & (ps["mode"] == m) & (ps.target == t)][k].mean())
        out[t] = {
            "mae_cf": g("cf", "mae"), "mae_cal": g("cal", "mae"),
            "mae_constant_median_baseline": float(base_const), "constant_value": const,
            "mae_predict_calibration_label_baseline": float(base_callabel),
            "pearson_within_subject_macro": g("cf", "pearson"),
            "pearson_pooled": _pearson(c[f"{t}_hat"].to_numpy(float), c[f"{t}_true"].to_numpy(float)),
            "pred_std": float(np.nanstd(c[f"{t}_hat"])), "label_std": float(np.nanstd(c[f"{t}_true"])),
            **({"mae_cal_rep_oracle": g("cal_rep", "mae")} if "cal_rep" in set(ps["mode"]) else {}),
            "cf_beats_constant": bool(g("cf", "mae") < base_const),
            "cal_beats_calibration_label": bool(g("cal", "mae") < base_callabel),
        }
    return out
