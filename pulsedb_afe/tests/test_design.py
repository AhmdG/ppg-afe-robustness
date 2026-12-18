import numpy as np
import yaml
from pathlib import Path
from pulsedb_afe.afe.reference import SubjectReference
from pulsedb_afe.experiments.design import build_conditions, make_afe, select_queries, PARAMS

STUDY = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "study.yaml"))
REF = SubjectReference.from_windows([40 + np.sin(np.arange(1250) / 20.0) * 5 + np.random.default_rng(0).normal(0, .1, 1250)])


def test_grids_match_spec_v2_0_phase1():
    g = STUDY["grids"]
    assert g["lpf_hz"] == [30.0, 20.0, 15.0, 10.0, 8.0, 6.0, 4.0, 2.0]
    assert g["hpf_hz"] == [0.05, 0.10, 0.25, 0.50, 1.00]
    assert g["snr_db"] == [40.0, 30.0, 25.0, 20.0, 15.0, 10.0, 5.0]
    assert g["fs_hz"] == [100.0, 62.5, 50.0, 31.25, 25.0]
    assert g["fs_hz_extension"] == [20.0, 16.0, 12.5, 10.0]
    assert STUDY["specification"]["version"] == "2.0"
    assert g["bits"] == [12, 10, 8, 6, 5, 4] and g["clip_rel"] == [1.0, 0.9, 0.8, 0.7, 0.6]
    assert STUDY["afe"]["noise_repetitions"] == 5 and STUDY["afe"]["random_seed_base"] == 20261014
    assert STUDY["afe"]["filter_order"] == 1 and STUDY["calibration"]["max_query_segments_per_subject"] == 50
    assert STUDY["metrics"]["bootstrap_repetitions"] == 2000


def test_v2_e2b_sampling_extension_is_separate():
    path = Path(__file__).resolve().parents[1] / "config" / "study_v2_e2b_sampling.yaml"
    ext = yaml.safe_load(open(path))
    assert ext["specification"]["phase"] == "e2b_sampling_extension_exploratory"
    assert ext["grids"]["fs_hz"] == [20.0, 16.0, 12.5, 10.0]
    c = build_conditions(ext, ("fs_hz",))
    assert [x.cid for x in c] == ["clean", "fs_hz=20", "fs_hz=16", "fs_hz=12.5", "fs_hz=10"]


def test_conditions_one_at_a_time_clean_first():
    c = build_conditions(STUDY)
    assert c[0].cid == "clean" and len(c) == 1 + 8 + 5 + 7 + 5 + 6 + 5
    assert len({x.cid for x in c}) == len(c)
    assert [x.n_reps for x in c if x.param == "snr_db"] == [5] * 7 and all(x.n_reps == 1 for x in c if x.param != "snr_db")
    assert {x.param for x in build_conditions(STUDY, ("lpf_hz",))} == {"clean", "lpf_hz"}


def test_only_the_swept_stage_is_enabled():
    for cond in build_conditions(STUDY):
        afe = make_afe(cond, REF, 125.0, STUDY)
        c = afe.config
        enabled = {"lpf_hz": c.analog_lp_hz is not None, "hpf_hz": c.analog_hp_hz is not None,
                   "snr_db": c.noise_sigma is not None, "fs_hz": c.fs_target is not None,
                   "bits": c.quantization_bits is not None, "clip_rel": c.clip_v_min is not None}
        assert sum(enabled.values()) == (0 if cond.param == "clean" else 1)
        assert afe.is_identity == (cond.param == "clean") and c.analog_order == 1
        if cond.param in enabled:
            assert enabled[cond.param]


def test_noise_seed_depends_on_realization_only():
    cond = [x for x in build_conditions(STUDY) if x.cid == "snr_db=20"][0]
    s = [make_afe(cond, REF, 125.0, STUDY, rep=r).config.noise_seed for r in range(5)]
    assert s == [20261014 + r for r in range(5)]


def test_select_queries():
    assert list(select_queries(10, 50)) == list(range(10))
    e = select_queries(500, 50, "even"); assert len(e) == 50 and e[0] == 0 and e[-1] == 499 and np.all(np.diff(e) > 0)
    assert list(select_queries(500, 50, "first")) == list(range(50))
