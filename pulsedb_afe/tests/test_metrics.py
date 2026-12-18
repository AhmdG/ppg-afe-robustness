import numpy as np
import pandas as pd
from pulsedb_afe.analysis import metrics as M

def _make(shift_by_cid, fail_cal=None):
    """3 subjects, subject bias b_s on clean; condition cid adds a constant shift to every prediction."""
    rows = []; b = {"s1": 2.0, "s2": 3.0, "s3": 4.0}
    lv = {"clean": np.nan, "lpf_hz=10": 10.0, "lpf_hz=2": 2.0}
    for cid, shift in shift_by_cid.items():
        for s, bias in b.items():
            for k in range(6):
                role = "cal" if k == 0 else "query"
                true_s, true_d = 110 + 3 * k, 70 + 2 * k
                hat_s = true_s + bias + shift; hat_d = true_d + bias / 2 + shift / 2
                if fail_cal == (cid, s) and role == "cal": hat_s = hat_d = np.nan
                rows.append((cid, "clean" if cid == "clean" else "lpf_hz", lv[cid], 0, s, k, role, float(k),
                             true_s, true_d, hat_s, hat_d))
    return pd.DataFrame(rows, columns=["cid", "param", "level", "rep", "subject", "segment_index", "role", "t0",
                                       "SBP_true", "DBP_true", "SBP_hat", "DBP_hat"])


def _run(pred, B=200):
    meta = M.cond_meta(pred); ev = M.eval_table(pred); ps = M.per_subject(ev)
    return ev, ps, M.macro_table(ps, meta, B, 1)


def test_calibration_absorbs_constant_shift_but_cf_does_not():
    ev, ps, mac = _run(_make({"clean": 0.0, "lpf_hz=10": 1.0, "lpf_hz=2": 5.0}))
    g = lambda cid, m, t, k: float(mac[(mac.cid == cid) & (mac["mode"] == m) & (mac.target == t)][k].iloc[0])
    assert np.isclose(g("clean", "cf", "SBP", "mae"), 3.0) and np.isclose(g("clean", "cal", "SBP", "mae"), 0.0)
    assert np.isclose(g("lpf_hz=10", "cf", "SBP", "delta_mae"), 1.0)      # (3+4+5)/3 - 3
    assert np.isclose(g("lpf_hz=10", "cal", "SBP", "delta_mae"), 0.0)
    assert np.isclose(g("lpf_hz=2", "cf", "DBP", "delta_mae"), 2.5)
    assert g("lpf_hz=10", "cf", "SBP", "delta_lo") <= 1.0 <= g("lpf_hz=10", "cf", "SBP", "delta_hi")
    assert np.isclose(g("clean", "cf", "SBP", "pearson"), 1.0)


def test_failed_cal_window_nans_only_cal_mode():
    ev, ps, mac = _run(_make({"clean": 0.0, "lpf_hz=10": 1.0, "lpf_hz=2": 5.0}, fail_cal=("lpf_hz=10", "s2")))
    r = ps[(ps.cid == "lpf_hz=10") & (ps.subject == "s2") & (ps.target == "SBP")].set_index("mode")
    assert np.isnan(r.loc["cal", "mae"]) and np.isclose(r.loc["cf", "mae"], 4.0)
    m = mac[(mac.cid == "lpf_hz=10") & (mac.target == "SBP")].set_index("mode")
    assert m.loc["cal", "n_subjects"] == 2 and m.loc["cf", "n_subjects"] == 3
    f = M.failures_by_condition(_make({"clean": 0.0, "lpf_hz=10": 1.0}, fail_cal=("lpf_hz=10", "s2")))
    assert f.set_index("cid").loc["lpf_hz=10", "n_failed"] == 1


def test_tolerance_table_scans_mild_to_severe():
    _, _, mac = _run(_make({"clean": 0.0, "lpf_hz=10": 1.0, "lpf_hz=2": 5.0}))
    t = M.tolerance_table(mac, (0.5, 2.0)).set_index(["mode", "target", "threshold_mmHg", "rule"])
    assert pd.isna(t.loc[("cf", "SBP", 0.5, "point")].tolerated_level)   # NaN = not even the mildest level is tolerated
    assert t.loc[("cf", "SBP", 2.0, "point")].tolerated_level == 10.0
    assert t.loc[("cf", "SBP", 2.0, "point")].first_violating_level == 2.0
    assert t.loc[("cal", "SBP", 0.5, "point")].tolerated_level == 2.0          # calibration absorbs everything


def test_e0_diagnostics_baselines():
    ev, ps, _ = _run(_make({"clean": 0.0}))
    e = M.e0_diagnostics(ev, ps)
    assert e["SBP"]["cf_beats_constant"] is False or isinstance(e["SBP"]["cf_beats_constant"], bool)
    assert e["SBP"]["cal_beats_calibration_label"] is True          # calibrated MAE 0 < |y - y_cal|
    assert e["n_subjects"] == 3 and e["SBP"]["pred_std"] > 0


def test_bootstrap_is_reproducible_and_paired():
    pred = _make({"clean": 0.0, "lpf_hz=10": 1.0})
    a = _run(pred)[2]; b = _run(pred)[2]
    pd.testing.assert_frame_equal(a, b)


def test_cal_rep_mode_scores_same_queries_and_dpearson_present():
    pred = _make({"clean": 0.0, "lpf_hz=10": 1.0})
    rep = pred[pred.role == "cal"].copy(); rep["role"] = "cal_rep"
    # representative label offset: true label +4 -> calibrated prediction shifted by +4 vs 'cal'
    rep["SBP_true"] += 4.0; rep["DBP_true"] += 4.0
    pred = pd.concat([pred, rep], ignore_index=True)
    ev = M.eval_table(pred); ps = M.per_subject(ev)
    assert M.available_modes(ev) == ["cf", "cal", "cal_rep"]
    mac = M.macro_table(ps, M.cond_meta(pred), 100, 1)
    g = lambda m: float(mac[(mac.cid == "clean") & (mac["mode"] == m) & (mac.target == "SBP")].mae.iloc[0])
    assert np.isclose(g("cal"), 0.0) and np.isclose(g("cal_rep"), 4.0)
    r = mac[(mac.cid == "lpf_hz=10") & (mac.target == "SBP") & (mac["mode"] == "cf")].iloc[0]
    assert np.isclose(r.delta_pearson, 0.0) and r.pred_std > 0 and r.dpearson_lo <= r.dpearson_hi


def test_dpearson_detects_shrinkage_that_mae_rewards():
    """noise-like shrinkage toward the mean lowers MAE but must lower Pearson too."""
    rng = np.random.default_rng(0); rows = []
    for s in ("a", "b", "c", "d"):
        truth = 120 + rng.normal(0, 10, 40); hat = 100 + (truth - 120) * 0.8 + rng.normal(0, 4, 40)
        for cid, w in (("clean", 1.0), ("snr_db=5", 0.2)):
            h = 120 + (hat - 120) * w + rng.normal(0, 8, 40) * (cid != "clean")
            for k in range(40):
                role = "cal" if k == 0 else "query"
                rows.append((cid, "clean" if cid == "clean" else "snr_db", np.nan if cid == "clean" else 5.0, 0, s, k, role, float(k),
                             truth[k], truth[k] / 2, h[k], h[k] / 2))
    pred = pd.DataFrame(rows, columns=["cid", "param", "level", "rep", "subject", "segment_index", "role", "t0",
                                       "SBP_true", "DBP_true", "SBP_hat", "DBP_hat"])
    ev = M.eval_table(pred); ps = M.per_subject(ev); mac = M.macro_table(ps, M.cond_meta(pred), 100, 1)
    r = mac[(mac.cid == "snr_db=5") & (mac.target == "SBP") & (mac["mode"] == "cf")].iloc[0]
    assert r.delta_mae < 0 and r.delta_pearson < 0 and r.pred_std < 10


def test_centered_metric_ignores_pure_bias_shift_and_tolerance_rule():
    """A constant prediction shift moves MAE (even 'improves' it) but not the bias-free error."""
    pred = _make({"clean": 0.0, "lpf_hz=10": -1.0, "lpf_hz=2": 5.0})      # -1: shifts toward the labels
    meta = M.cond_meta(pred); ps = M.per_subject(M.eval_table(pred)); mac = M.macro_table(ps, meta, 100, 1)
    r = mac[(mac.cid == "lpf_hz=10") & (mac.target == "SBP") & (mac["mode"] == "cf")].iloc[0]
    assert r.delta_mae < 0 and np.isclose(r.delta_centered, 0.0) and np.isclose(r.mae_centered, 0.0)
    t = M.tolerance_table(mac, (0.5,)).set_index(["mode", "target", "threshold_mmHg", "rule"])
    assert t.loc[("cf", "SBP", 0.5, "centered")].tolerated_level == 2.0       # no bias-free damage at all
