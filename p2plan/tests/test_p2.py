import builtins, hashlib, os, sys, subprocess, textwrap
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import p2_allocate as A, p2_plan as P

SPEC = os.environ.get("P2_SPEC", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../pulsedb_afe/spec/afe_bp_specification_v2_0.py")))
STUDY = os.environ.get("P2_STUDY", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../pulsedb_afe/config/study.yaml")))
INP = os.environ.get("P2_INPUTS", "")


def synthetic_ids():
    ids = [f"p{n:06d}" for n in range(6, 6 + 1385)]          # fake ids, 1385 of them
    ids = list(A.PILOTS) + [i for i in ids if i not in A.PILOTS][:1380]
    return ids


def test_allocation_is_deterministic_and_independent_of_input_order():
    ids = synthetic_ids(); a = A.allocate(ids); b = A.allocate(list(reversed(ids)))
    assert a["order"] == b["order"]
    assert A.allocate(ids, seed=1)["order"] != a["order"]


def test_sizes_zero_overlap_and_pilot_exclusion():
    r = A.allocate(synthetic_ids())
    assert r["pool_size"] == 1380 and len(r["reserve"]) == 500 and len(r["screening"]) == 880
    flat = [x for b in r["batches"] for x in b]
    assert flat == r["screening"] and len(r["batches"]) == 18 and all(len(b) == 50 for b in r["batches"][:-1]) and len(r["batches"][-1]) == 30
    s_res, s_scr, s_pil = set(r["reserve"]), set(r["screening"]), set(A.PILOTS)
    assert not (s_res & s_scr) and not (s_res & s_pil) and not (s_scr & s_pil)
    assert len(s_res | s_scr) == 1380


def test_namespace_guard_and_duplicates():
    with pytest.raises(ValueError): A.normalise(["p000001_1"])
    with pytest.raises(ValueError): A.normalise(["P000001"])
    with pytest.raises(ValueError): A.normalise(["p000001", "p000001"])


def test_missing_pilot_is_a_stop():
    with pytest.raises(ValueError): A.allocate([f"p{n:06d}" for n in range(100, 1500)])


def test_cli_refuses_draft_and_hash_mismatch(tmp_path):
    prot = tmp_path / "p.yaml"; prot.write_text("status: DRAFT_NOT_FROZEN\n")
    cand = tmp_path / "c.txt"; cand.write_text("\n".join(synthetic_ids()))
    base = ["execute", "--candidates", str(cand), "--protocol", str(prot), "--freeze-sha256", "0" * 64, "--out-root", str(tmp_path)]
    with pytest.raises(SystemExit): A.main(base)
    prot.write_text("status: FROZEN\n")
    with pytest.raises(SystemExit): A.main(base)
    assert not any(p.name.startswith("p2_allocation") for p in tmp_path.iterdir())


def test_twelve_hypotheses_match_specification():
    import yaml
    H = P.hypotheses(SPEC, yaml.safe_load(open(STUDY))["grids"])
    got = {(h["target"], h["param"]): h["level"] for h in H}
    assert got[("SBP", "lpf_hz")] == 4.0 and got[("SBP", "fs_hz")] == 25.0 and got[("DBP", "bits")] == 4 and got[("DBP", "clip_rel")] == 0.7
    assert got[("SBP", "bits")] == 5 and got[("DBP", "snr_db")] == 10.0 and got[("DBP", "hpf_hz")] == 0.25 and len(got) == 12


@pytest.mark.skipif(not INP, reason="set P2_INPUTS for archived planning inputs")
def test_closed_form_reproduces_archived_orientation_numbers():
    d = pd.read_csv(INP); r = d[(d.role == "hypothesis") & (d.target == "SBP") & (d.param == "lpf_hz")].iloc[0]
    assert P.closed_form_N(r.mean_dmae, r.sd_subject_dmae, r.se, 0.0, 1.0, 0.8) == r["N_for_power80_sdx1"]


def test_simulation_agrees_with_normal_approximation_on_synthetic_data():
    rng = np.random.default_rng(0); X = rng.normal(0.3, 1.5, size=(144, 3))
    se = P.boot_se(X, 2000, 20261014); Xs = P.transform(X, 1.0, 1.25, se)
    sim = P.simulate(Xs, [100, 250], outer=300, inner=500, seed=1)
    for N in (100, 250):
        for h in range(3):
            pn = P.power_normal(N, X[:, h].mean(), X[:, h].std(ddof=1), se[h], 1.0, 1.25)
            assert abs(sim[N][h] - pn) < 0.12


@pytest.mark.skipif(not INP, reason="set P2_INPUTS for archived planning inputs")
def test_planning_reads_only_declared_inputs(tmp_path, monkeypatch):
    import yaml
    opened = []; real = builtins.open
    def spy(f, *a, **k):
        if isinstance(f, (str, os.PathLike)): opened.append(os.path.abspath(str(f)))
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    real_read = pd.read_csv
    def spy_csv(f, *a, **k):
        opened.append(os.path.abspath(str(f))); return real_read(f, *a, **k)
    monkeypatch.setattr(pd, "read_csv", spy_csv)
    P.main(["--spec", SPEC, "--study", STUDY, "--from-inputs", INP, "--out-root", str(tmp_path)])
    allowed = {os.path.abspath(p) for p in (SPEC, STUDY, INP)}
    reads = {p for p in opened if not p.startswith(str(tmp_path))}
    assert reads <= allowed, reads - allowed


def test_scenario_transform_shifts_mean_and_scales_sd():
    X = np.random.default_rng(2).normal(size=(50, 2)); se = np.array([0.1, 0.2]); Y = P.transform(X, 1.0, 1.25, se)
    assert np.allclose(Y.mean(0), X.mean(0) + se) and np.allclose(Y.std(0, ddof=1), 1.25 * X.std(0, ddof=1))
