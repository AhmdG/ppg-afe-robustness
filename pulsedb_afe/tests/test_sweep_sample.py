"""End-to-end E1/E2/E3 engine on ONE real subject with a stub model (no torch needed).
PULSEDB_SAMPLE_MAT=/path/p999968.mat"""
import copy, os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from pulsedb_afe.data.subject_mat import SubjectMat
from pulsedb_afe.experiments.design import build_conditions
from pulsedb_afe.experiments.sweep import process_subject, COLS
from pulsedb_afe.processing.digital_filter import make_bandpass_sos
from pulsedb_afe.processing.pipeline import PipelineParams, build_context, reconstruct
from pulsedb_afe.analysis.summarize import summarize

_p = os.environ.get("PULSEDB_SAMPLE_MAT")
SAMPLE = Path(_p) if _p else None
pytestmark = pytest.mark.skipif(SAMPLE is None or not SAMPLE.is_file(), reason="sample .mat not provided")
STUDY = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "study.yaml"))
STUDY["calibration"]["max_query_segments_per_subject"] = 10
P = PipelineParams(); SOS = make_bandpass_sos(P.fs)
# stub 'frozen model': responds to waveform shape so degradations move the prediction
PRED = {"SBP": lambda a: 100 + 80 * a.mean(1) + 40 * a.std(1), "DBP": lambda a: 60 + 40 * a.mean(1)}


def _items(mat):
    out = []
    for i in range(mat.n):
        if build_context(mat, i, P) is not None:
            out.append({"idx": i, "SBP_true": 110.0 + 15 * np.sin(i / 7), "DBP_true": 70.0 + 8 * np.cos(i / 9)})
    return out


@pytest.fixture(scope="module")
def run():
    with SubjectMat(SAMPLE) as mat:
        items = _items(mat)
        conds = build_conditions(STUDY)
        rows, stats = process_subject(mat, "p999968", [dict(x) for x in items], conds, PRED, P, SOS, STUDY)
        rows2, _ = process_subject(mat, "p999968", [dict(x) for x in items], conds, PRED, P, SOS, STUDY)
        t0 = {x["idx"]: float(mat.get(x["idx"], "T")[0]) for x in items}
        refc = {}
        for i in sorted({r[5] for r in rows}):
            ctx, sl, _, _ = build_context(mat, i, P)
            refc[i] = reconstruct(ctx, sl, SOS, P)
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(rows2, columns=COLS), stats, refc, t0, conds


def test_deterministic_and_complete(run):
    a, b, stats, _, _, conds = run
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 12 * sum(c.n_reps for c in conds)      # cal + cal_rep + 10 queries
    assert (a.role == "cal").sum() == sum(c.n_reps for c in conds)


def test_cal_rep_is_oracle_closest_to_median_and_not_a_query(run):
    a, _, _, _, t0, _ = run
    c = a[a.cid == "clean"]
    rep = c[c.role == "cal_rep"]; cal = c[c.role == "cal"]; q = c[c.role == "query"]
    assert len(rep) == 1 and rep.segment_index.iloc[0] not in set(q.segment_index) | set(cal.segment_index)
    # independent recomputation from the FULL pool (labels are deterministic functions of idx)
    with SubjectMat(SAMPLE) as mat:
        items = sorted(_items(mat), key=lambda d: t0[d["idx"]])
    pool = items[1:]
    ms, md = np.median([d["SBP_true"] for d in pool]), np.median([d["DBP_true"] for d in pool])
    best = min(pool, key=lambda d: abs(d["SBP_true"] - ms) + abs(d["DBP_true"] - md))
    assert rep.segment_index.iloc[0] == best["idx"]


def test_calibration_is_earliest_and_cap_applied(run):
    a, _, _, _, t0, _ = run
    cal = a[a.role == "cal"].segment_index.unique(); q = a[a.role == "query"]
    assert len(cal) == 1 and t0[cal[0]] == min(t0.values())
    assert q.segment_index.nunique() == 10 and (q.t0 > a[a.role == "cal"].t0.iloc[0]).all()


def test_clean_condition_equals_reference_pipeline(run):
    a, _, _, refc, _, _ = run
    c = a[a.cid == "clean"]
    for r in c.itertuples():
        exp = PRED["SBP"](refc[r.segment_index].astype(np.float32)[None])[0]
        assert np.isclose(r.SBP_hat, exp, atol=1e-9)


def test_noise_realizations_and_segments_independent(run):
    a = run[0]
    s = a[(a.cid == "snr_db=10") & (a.role == "query")]
    pv = s.pivot(index="segment_index", columns="rep", values="SBP_hat")
    assert pv.shape[1] == 5 and (pv.std(axis=1) > 0).all()


def test_severe_degradations_move_predictions_mild_do_not(run):
    a = run[0]
    clean = a[a.cid == "clean"].set_index("segment_index").SBP_hat
    d = lambda cid: (a[(a.cid == cid) & (a.rep == 0)].set_index("segment_index").SBP_hat - clean).abs().mean()
    assert d("lpf_hz=2") > d("lpf_hz=30") and d("bits=4") > d("bits=12") and d("snr_db=5") > d("snr_db=40")
    assert d("clip_rel=0.6") > d("clip_rel=1") and d("fs_hz=25") > d("fs_hz=100")


def test_summarize_end_to_end(run, tmp_path):
    a = run[0]
    # three synthetic subjects (copies with shifted labels) so the bootstrap has something to resample
    parts = []
    for k, name in enumerate(("sA", "sB", "sC")):
        x = a.copy(); x["subject"] = name; x["SBP_true"] += 2 * k; x["DBP_true"] -= k; parts.append(x)
    pd.concat(parts).to_csv(tmp_path / "predictions.csv", index=False)
    r = summarize(tmp_path, Path(__file__).resolve().parents[1] / "config" / "study.yaml", B=100)
    m = r["macro"]
    assert set(m["mode"]) == {"cf", "cal", "cal_rep"} and m.cid.iloc[0] == "clean"
    assert np.isclose(m[(m.cid == "clean") & (m["mode"] == "cf")].delta_mae, 0).all()
    assert (tmp_path / "tolerance_table.csv").exists() and (tmp_path / "e0_diagnostics.json").exists()
    assert r["e0"]["n_subjects"] == 3 and "mae_cal_rep_oracle" in r["e0"]["SBP"]
    assert {"delta_pearson", "dpearson_lo", "dpearson_hi", "pred_std"} <= set(m.columns)
