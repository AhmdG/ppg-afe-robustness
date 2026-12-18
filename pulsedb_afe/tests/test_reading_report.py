import numpy as np, pandas as pd
from pulsedb_afe.analysis.reading_report import inband_snr_table, reading_table


def test_inband_snr_known_value():
    ref = pd.DataFrame({"ac_rms_broadband": [1.0, 2.0], "ac_rms_inband": [1.0, 2.0]})
    t = inband_snr_table(ref, [20.0], (0.5, 8.0), 125.0).iloc[0]
    frac = 7.5 / 62.5
    assert np.isclose(t.inband_snr_db_median, 20 - 10 * np.log10(frac))          # 29.21 dB: in-band is ~9.2 dB better than SNR_added
    assert np.isclose(t.broadband_to_inband_offset_db_median, 9.208, atol=1e-3) and t.n_subjects == 2


def test_inband_snr_uses_subject_inband_power():
    ref = pd.DataFrame({"ac_rms_broadband": [1.0], "ac_rms_inband": [0.5]})      # half the signal sits in-band -> 6 dB lower
    t = inband_snr_table(ref, [20.0]).iloc[0]
    assert np.isclose(t.inband_snr_db_median, 20 - 10 * np.log10(7.5 / 62.5) - 20 * np.log10(2))


def _macro(levels, d, dh, dc, dcm, dp_hi, std, target="SBP"):
    rows = [dict(cid="clean", param="clean", level=np.nan, mode="cf", target=target, delta_mae=0, delta_hi=0, delta_centered=0, dcentered_hi=0,
                 delta_pearson=0, dpearson_lo=0, dpearson_hi=0, pred_std=10.0, bias=1.0)]
    for i, lv in enumerate(levels):
        rows.append(dict(cid=f"x={lv}", param="x", level=lv, mode="cf", target=target, delta_mae=d[i], delta_hi=dh[i], delta_centered=dc[i],
                         dcentered_hi=dcm[i], delta_pearson=-0.01, dpearson_lo=-0.02, dpearson_hi=dp_hi[i], pred_std=std[i], bias=1.5))
    return pd.DataFrame(rows)


def test_reading_flags_are_descriptive_and_do_not_change_the_level():
    macro = _macro([1, 2, 3], d=[.1, .5, 2], dh=[.2, .9, 3], dc=[.1, 1.4, 2], dcm=[.2, 1.6, 3], dp_hi=[0.01, -0.01, -.05], std=[10, 8.0, 5])
    tol = pd.DataFrame([dict(param="x", mode="cf", target="SBP", threshold_mmHg=1.0, rule="conservative", tolerated_level=2.0,
                             first_violating_level=3.0, non_monotone=False)])
    r = reading_table(macro, tol).iloc[0]
    assert r.tolerated_level == 2 and r.reading_rule == "review"
    assert set(r.review_flags.split(";")) == {"centered_rule_not_met", "pearson_drop_CI_excludes_0", "pred_std_below_clean"}
    assert np.isclose(r.pred_std_rel_change, -0.2) and np.isclose(r.bias_change, 0.5)


def test_reading_all_and_none():
    macro = _macro([1, 2], d=[.1, .2], dh=[.2, .3], dc=[.1, .2], dcm=[.2, .3], dp_hi=[.01, .01], std=[10, 10.5])
    tol = pd.DataFrame([dict(param="x", mode="cf", target="SBP", threshold_mmHg=1.0, rule="conservative", tolerated_level=2.0,
                             first_violating_level=np.nan, non_monotone=False)])
    r = reading_table(macro, tol).iloc[0]
    assert r.is_all and r.reading_rule == "no_flag"
    tol2 = tol.assign(tolerated_level=np.nan, first_violating_level=1.0)
    assert reading_table(macro, tol2).iloc[0].reading_rule == "no_tolerated_level"
