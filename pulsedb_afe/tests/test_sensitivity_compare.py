"""Paired S-vs-main comparison on SYNTHETIC predictions with known tolerated levels."""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd, pytest, yaml
from pulsedb_afe.analysis.summarize import summarize
from pulsedb_afe.analysis import sensitivity_compare as SC
from pulsedb_afe.experiments.sensitivity import build_sensitivity_study

STUDY_PATH = Path(__file__).resolve().parents[1] / "config" / "study.yaml"
BASE = yaml.safe_load(open(STUDY_PATH))
GRIDS = {"lpf_hz": [30.0, 20.0, 10.0, 4.0], "hpf_hz": [0.05, 0.1, 0.25]}


def make_run(path: Path, err: dict, study: dict, subjects=range(12), n_q=6, seed=0, drop=()):
    """err[param] = added |error| per level (sign random per segment) -> macro dMAE ~ err.  Writes predictions + summarize outputs."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in subjects:
        if s in drop:
            continue
        name = f"s{s:02d}"; scale = 0.95 + 0.1 * (s % 3) / 2
        segs = [("cal", 0), ("cal_rep", 1)] + [("query", 2 + k) for k in range(n_q)]
        conds = [("clean", "clean", np.nan, 0.0)] + [(f"{p}={lv:g}", p, lv, err[p][i]) for p in GRIDS for i, lv in enumerate(GRIDS[p])]
        sign = {(role, i): rng.choice([-1, 1]) for role, i in segs}
        base = {(role, i): rng.normal(0, 0.05) for role, i in segs}
        for cid, p, lv, d in conds:
            for role, i in segs:
                sbp_t, dbp_t = 110.0 + i, 70.0 + i / 2
                e = base[(role, i)] + sign[(role, i)] * d * scale
                rows.append((cid, p, lv, 0, name, i, role, float(i), sbp_t, dbp_t, sbp_t + e, dbp_t + e))
    pd.DataFrame(rows, columns=["cid", "param", "level", "rep", "subject", "segment_index", "role", "t0",
                                "SBP_true", "DBP_true", "SBP_hat", "DBP_hat"]).to_csv(path / "predictions.csv", index=False)
    (path / "run_meta.json").write_text(json.dumps({"study": study, "fingerprints": {"SBP": "a", "DBP": "b"}}))
    summarize(path, STUDY_PATH, B=200)
    return path


MAIN_ERR = {"lpf_hz": [0.1, 0.3, 0.8, 2.0], "hpf_hz": [0.1, 0.3, 2.0]}          # headline tolerated: lpf 10 (idx2), hpf 0.1 (idx1)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    t = tmp_path_factory.mktemp("runs")
    out = {}
    for name, err, sid in (("main", MAIN_ERR, None),
                           ("same", MAIN_ERR, "S4"),
                           ("shift1", {"lpf_hz": [0.1, 0.3, 0.5, 0.7], "hpf_hz": [0.1, 0.3, 0.6]}, "S4"),         # lpf idx2->3 (+1), hpf idx1->2 (+1)
                           ("shift2", {"lpf_hz": [0.1, 1.5, 2.0, 3.0], "hpf_hz": [0.1, 0.3, 2.0]}, "S4")):       # lpf idx2->0 (-2)
        d = t / name; d.mkdir()
        study = BASE if sid is None else build_sensitivity_study(BASE, sid)
        out[name] = make_run(d, err, study, seed=1 if name == "main" else 1)
    return out


def test_main_headline_tolerated_levels_are_as_designed(runs):
    t = SC.tolerance_index_table(SC.Run(runs["main"]))
    h = t[(t["mode"] == "cf") & (t.rule == "conservative") & np.isclose(t.threshold_mmHg, 1.0)]
    got = {(r.param, r.target): r.idx for r in h.itertuples()}
    assert got == {("lpf_hz", "SBP"): 2, ("lpf_hz", "DBP"): 2, ("hpf_hz", "SBP"): 1, ("hpf_hz", "DBP"): 1}


def test_identical_run_is_immaterial_with_zero_shift(runs):
    r, shifts = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(runs["same"]), 100)
    assert r["headline"]["verdict"] == "immaterial" and r["headline"]["max_abs_shift_steps"] == 0
    assert r["study_check"]["ok"] and r["study_check"]["same_checkpoints"] is True


def test_one_grid_step_is_still_immaterial_two_is_a_result(runs):
    r1, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(runs["shift1"]), 100)
    assert r1["headline"]["max_abs_shift_steps"] == 1 and r1["headline"]["verdict"] == "immaterial"
    r2, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(runs["shift2"]), 100)
    assert r2["headline"]["max_abs_shift_steps"] == 2 and r2["headline"]["verdict"].startswith("RESULT")
    assert "lpf_hz/SBP -2" in r2["headline"]["reason"]


def test_missing_affected_parameter_is_incomplete(runs):
    # S1 affects snr_db; the synthetic runs have none -> cannot be judged
    r, _ = SC.compare_one("S1", SC.Run(runs["main"]), SC.Run(runs["same"]), 100)
    assert r["headline"]["verdict"] in ("INCOMPLETE", "INVALID RUN (settings/checkpoints differ from the declared sensitivity)")
    assert "snr_db" in r["headline"]["affected_params_missing_from_run"]


def test_run_that_changed_more_than_declared_is_invalid(runs, tmp_path):
    bad = build_sensitivity_study(BASE, "S4"); bad["grids"] = copy.deepcopy(bad["grids"]); bad["calibration"]["query_selection"] = "first"
    d = tmp_path / "bad"; d.mkdir(); make_run(d, MAIN_ERR, bad)
    r, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(d), 100)
    assert r["study_check"]["unexpected_keys"] == ["calibration.query_selection"]
    assert r["headline"]["verdict"].startswith("INVALID RUN")
    # and a run that never applied the declared override
    d2 = tmp_path / "noop"; d2.mkdir(); make_run(d2, MAIN_ERR, BASE)
    r2, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(d2), 100)
    assert r2["study_check"]["declared_but_not_changed"] == ["afe.filter_order"] and r2["headline"]["verdict"].startswith("INVALID")


def test_changed_checkpoints_invalidate(runs, tmp_path):
    d = tmp_path / "ck"; d.mkdir(); make_run(d, MAIN_ERR, build_sensitivity_study(BASE, "S4"))
    meta = json.loads((d / "run_meta.json").read_text()); meta["fingerprints"]["SBP"] = "zzz"
    (d / "run_meta.json").write_text(json.dumps(meta))
    r, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(d), 100)
    assert r["headline"]["verdict"].startswith("INVALID")


def test_paired_delta_diff_is_zero_for_identical_and_positive_for_worse(runs):
    z = SC.paired_delta_diff(SC.Run(runs["main"]), SC.Run(runs["same"]), B=200)
    assert z[(z.metric == "mae")].mean_diff.abs().max() < 1e-12
    w = SC.paired_delta_diff(SC.Run(runs["main"]), SC.Run(runs["shift2"]), B=200)
    x = w[(w.cid == "lpf_hz=20") & (w.metric == "mae") & (w["mode"] == "cf") & (w.target == "SBP")].iloc[0]
    assert x.diff_lo > 0 and 1.0 < x.mean_diff < 1.4 and x.n_subjects == 12      # ~ (1.5-0.3)*scale


def test_unequal_subject_sets_are_paired_on_the_common_ones(runs, tmp_path):
    d = tmp_path / "drop"; d.mkdir(); make_run(d, MAIN_ERR, build_sensitivity_study(BASE, "S4"), drop=(0, 1))
    r, _ = SC.compare_one("S4", SC.Run(runs["main"]), SC.Run(d), 100)
    assert r["subjects_only_in_main"] == ["s00", "s01"]
    z = SC.paired_delta_diff(SC.Run(runs["main"]), SC.Run(d), B=100)
    assert z.n_subjects.max() == 10


def test_query_overlap(runs):
    ov = SC.query_overlap(runs["main"] / "predictions.csv", runs["same"] / "predictions.csv")
    assert (ov.jaccard == 1).all() and len(ov) == 12


def test_cli_writes_report(runs, tmp_path):
    out = tmp_path / "rep"
    SC.main(["--main-run", str(runs["main"]), "--sens", f"S4={runs['shift1']}", "--out-dir", str(out), "--bootstrap", "100"])
    md = (out / "sensitivity_report.md").read_text()
    assert "S4" in md and "immaterial" in md
    for f in ("sensitivity_summary.json", "tolerance_shift_long.csv", "paired_delta_diff.csv", "query_overlap.csv"):
        assert (out / f).exists()
    with pytest.raises(SystemExit):
        SC.main(["--main-run", str(runs["main"]), "--sens", "S9=x", "--out-dir", str(out)])
