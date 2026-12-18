"""Headline table with the spec's READING RULE and in-band pulsatile SNR. Torch-free; reads summarize outputs.

Specification v2.0: a level counts as 'tolerated' only if dMAE AND d_pearson / pred_std show no compensating
shrinkage or bias shift; NEVER quote SNR_added as an in-band requirement.  The spec gives NO numerical cut-off for
d_pearson / pred_std, so none is invented here: the table reports the values at the tolerated level and raises
descriptive review flags.  Nothing in this module changes a tolerated level.

    python -m pulsedb_afe.analysis.reading_report --run-dir runs/sweep [--subject-reference runs/sweep/subject_reference.csv]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .sensitivity_compare import tolerated_index

CFG = Path(__file__).resolve().parents[1] / "config"


def inband_snr_table(ref: pd.DataFrame, snr_levels, band_hz=(0.5, 8.0), fs_hz=125.0) -> pd.DataFrame:
    """In-band PULSATILE SNR for white noise sigma = ac_rms_broadband / 10**(SNR_added/20) (subject reference).
    Noise inside the band: sigma^2 * (f_hi - f_lo) / (fs/2) (ideal-band approximation of the digital band-pass);
    signal: the subject's 0.5-8 Hz AC RMS. Reported as median [IQR] over subjects."""
    frac = (band_hz[1] - band_hz[0]) / (fs_hz / 2.0)
    rows = []
    for snr in snr_levels:
        sigma = ref.ac_rms_broadband / 10 ** (snr / 20.0)
        v = 20 * np.log10(ref.ac_rms_inband / (sigma * np.sqrt(frac)))
        rows.append(dict(level=snr, inband_snr_db_median=float(np.median(v)), inband_snr_db_q25=float(np.quantile(v, .25)),
                         inband_snr_db_q75=float(np.quantile(v, .75)),
                         broadband_to_inband_offset_db_median=float(np.median(v - snr)), n_subjects=int(len(v))))
    return pd.DataFrame(rows)


def reading_table(macro: pd.DataFrame, tol: pd.DataFrame, thr: float = 1.0) -> pd.DataFrame:
    rows = []
    t = tol[(tol["mode"] == "cf") & (tol.rule == "conservative") & np.isclose(tol.threshold_mmHg, thr)]
    for r in t.itertuples(index=False):
        g = macro[(macro.param == r.param) & (macro["mode"] == "cf") & (macro.target == r.target)].reset_index(drop=True)
        clean = macro[(macro.cid == "clean") & (macro["mode"] == "cf") & (macro.target == r.target)].iloc[0]
        lv = list(g.level)
        idx = tolerated_index(r, lv)
        is_all = bool(pd.isna(r.first_violating_level))
        row = dict(param=r.param, target=r.target, threshold_mmHg=thr, tolerated_level=None if idx < 0 else lv[idx],
                   is_all=is_all, non_monotone=bool(r.non_monotone),
                   first_violating_level=None if is_all else r.first_violating_level)
        if idx >= 0:
            x = g.iloc[idx]
            row.update(delta_mae=x.delta_mae, delta_hi=x.delta_hi, delta_centered=x.delta_centered, dcentered_hi=x.dcentered_hi,
                       delta_pearson=x.delta_pearson, dpearson_lo=x.dpearson_lo, dpearson_hi=x.dpearson_hi,
                       pred_std=x.pred_std, pred_std_rel_change=x.pred_std / clean.pred_std - 1.0, bias=x.bias,
                       bias_change=x.bias - clean.bias)
            flags = []
            if not x.delta_centered < thr:
                flags.append("centered_rule_not_met")
            if x.dpearson_hi < 0:
                flags.append("pearson_drop_CI_excludes_0")
            if x.pred_std < clean.pred_std:
                flags.append("pred_std_below_clean")
            row["review_flags"] = ";".join(flags)
            row["reading_rule"] = "review" if flags else "no_flag"
        else:
            row["reading_rule"] = "no_tolerated_level"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--study", type=Path, default=None, help="default: study stored in run_meta.json")
    ap.add_argument("--subject-reference", type=Path, default=None, help="default: <run-dir>/subject_reference.csv")
    ap.add_argument("--config", type=Path, default=CFG / "reference.yaml")
    ap.add_argument("--threshold", type=float, default=1.0)
    a = ap.parse_args(argv)
    macro, tol = pd.read_csv(a.run_dir / "summary_macro.csv"), pd.read_csv(a.run_dir / "tolerance_table.csv")
    tab = reading_table(macro, tol, a.threshold)
    tab.to_csv(a.run_dir / "headline_reading_table.csv", index=False)
    out = {"headline_reading_table": str(a.run_dir / "headline_reading_table.csv")}
    study = yaml.safe_load(open(a.study)) if a.study else json.loads((a.run_dir / "run_meta.json").read_text()).get("study")
    ref_path = a.subject_reference or a.run_dir / "subject_reference.csv"
    seg = (study or {}).get("afe", {}).get("noise_reference", "subject") == "segment"
    if seg:
        out["inband_snr"] = "skipped: noise_reference=segment (sigma follows each segment's own AC RMS)"
    elif ref_path.exists():
        pp = yaml.safe_load(open(a.config))["preprocessing"]
        snr = sorted(macro[macro.param == "snr_db"].level.unique(), reverse=True)
        t = inband_snr_table(pd.read_csv(ref_path), snr, tuple(pp["filter"]["band_hz"]), pp["fs"])
        t.to_csv(a.run_dir / "inband_snr_table.csv", index=False)
        out["inband_snr"] = str(a.run_dir / "inband_snr_table.csv")
    else:
        out["inband_snr"] = (f"skipped: {ref_path} not found; create it with python -m pulsedb_afe.experiments.subject_reference "
                             f"--data-dir ... --out {ref_path}")
    print(tab.to_string(index=False)); print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
