import copy
from pathlib import Path
import numpy as np, pytest, yaml
from pulsedb_afe.afe.reference import SubjectReference
from pulsedb_afe.experiments import sensitivity as S
from pulsedb_afe.experiments.design import build_conditions, make_afe
from pulsedb_afe.provenance import diff_settings

CFGDIR = Path(__file__).resolve().parents[1] / "config"
BASE = yaml.safe_load(open(CFGDIR / "study.yaml"))
WIN = 40 + np.sin(np.arange(1250) / 20.0) * 5 + np.random.default_rng(0).normal(0, .3, 1250)


def ref_for(study):
    """The sweep builds the locked reference from the STUDY's percentile settings (S2 changes them)."""
    return SubjectReference.from_windows([WIN, WIN * 1.1], study["afe"]["ref_peak_pct"], tuple(study["afe"]["ref_range_pct"]))


def effective(cfg):
    """Behaviour-relevant AFE settings: a stage's parameters are irrelevant while the stage is off."""
    import dataclasses
    if cfg.analog_lp_hz is None and cfg.analog_hp_hz is None:
        cfg = dataclasses.replace(cfg, analog_order=0)
    if cfg.noise_sigma is None:
        cfg = dataclasses.replace(cfg, noise_seed=0)
    return cfg


def test_registry_has_s1_to_s6_with_spec_values():
    assert list(S.SENSITIVITIES) == ["S1", "S2", "S3", "S4", "S5", "S6"]
    d = {sid: S.declared_diff(BASE, sid) for sid in S.SENSITIVITIES}
    assert d["S1"] == {"afe.noise_reference"}
    assert d["S2"] == {"afe.ref_range_pct", "afe.ref_peak_pct"}
    assert d["S3"] == {"calibration.query_selection"}
    assert d["S4"] == {"afe.filter_order"}
    assert d["S5"] == {"afe.random_seed_base", "afe.noise_repetitions"}
    assert d["S6"] == {"eligibility.min_eligible_segments_per_subject"}
    s = lambda k: S.build_sensitivity_study(BASE, k)
    assert s("S2")["afe"]["ref_range_pct"] == [0.5, 99.5] and s("S2")["afe"]["ref_peak_pct"] == 99.0
    assert s("S3")["calibration"]["query_selection"] == "first" and s("S4")["afe"]["filter_order"] == 2
    assert s("S5")["afe"]["noise_repetitions"] == 10 and s("S5")["afe"]["random_seed_base"] not in range(20261014, 20261024)
    assert s("S6")["eligibility"]["min_eligible_segments_per_subject"] == 10


def test_each_sensitivity_changes_exactly_its_declared_keys_and_nothing_else():
    for sid in S.SENSITIVITIES:
        sens = S.build_sensitivity_study(BASE, sid)
        assert set(diff_settings(BASE, sens)) == S.declared_diff(BASE, sid)
        assert sens["grids"] == BASE["grids"] and sens["metrics"] == BASE["metrics"]


def test_shipped_configs_are_the_generated_ones(tmp_path):
    S.write_configs(tmp_path)
    for p in tmp_path.glob("*.yaml"):
        shipped = CFGDIR / "sensitivity" / p.name
        assert shipped.exists() and yaml.safe_load(open(shipped)) == yaml.safe_load(open(p)), p.name
    assert len(list((CFGDIR / "sensitivity").glob("*.yaml"))) == 6


def test_parameters_declared_unaffected_really_build_identical_afe():
    """Justifies running only the affected parameters: conditions of the other parameters are byte-identical."""
    for sid, (_, _, _, affected) in S.SENSITIVITIES.items():
        sens = S.build_sensitivity_study(BASE, sid)
        for cond in build_conditions(BASE):
            if cond.param in affected:
                continue
            for rep in range(cond.n_reps):
                a = effective(make_afe(cond, ref_for(BASE), 125.0, BASE, rep=rep, segment_window=WIN).config)
                b = effective(make_afe(cond, ref_for(sens), 125.0, sens, rep=rep, segment_window=WIN).config)
                assert a == b, (sid, cond.cid)


def test_affected_parameters_really_change():
    for sid, (_, _, _, affected) in S.SENSITIVITIES.items():
        if sid in ("S3", "S6"):
            continue                                   # these act on the query set / subject set, not on AFE configs
        sens = S.build_sensitivity_study(BASE, sid)
        for p in affected:
            cond = [c for c in build_conditions(BASE) if c.param == p][-1]
            assert effective(make_afe(cond, ref_for(BASE), 125.0, BASE, rep=1, segment_window=WIN * 1.3).config) != effective(make_afe(cond, ref_for(sens), 125.0, sens, rep=1, segment_window=WIN * 1.3).config), (sid, p)


def test_s5_realisations_do_not_reuse_main_seeds():
    base_seeds = {BASE["afe"]["random_seed_base"] + r for r in range(BASE["afe"]["noise_repetitions"])}
    s5 = S.build_sensitivity_study(BASE, "S5")
    s5_seeds = {s5["afe"]["random_seed_base"] + r for r in range(s5["afe"]["noise_repetitions"])}
    assert not base_seeds & s5_seeds and len(s5_seeds) == 10


def test_commands_cover_all_and_restrict_params():
    cmds = S.commands("$PWD", "runs", "runs/sweep", full_grid=False)
    sweeps = [c for c in cmds if ".sweep" in c]
    assert len(sweeps) == 6 and "--only snr_db" in sweeps[0] and "--only" not in sweeps[2] and "--only" not in sweeps[5]
    assert "--only lpf_hz,hpf_hz" in sweeps[3] and cmds[-1].count("--sens") == 6
