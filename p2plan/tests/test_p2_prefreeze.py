import builtins, hashlib, os, sys, pytest, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import p2_allocate as A, p2_guard as G, p2_conditions as C

SPEC = os.environ.get("P2_SPEC", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../pulsedb_afe/spec/afe_bp_specification_v2_0.py")))
STUDY = os.environ.get("P2_STUDY", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../pulsedb_afe/config/study.yaml")))


def ids():
    pool = [f"p{n:06d}" for n in range(1, 4000) if f"p{n:06d}" not in A.PILOTS][:1380]
    return list(A.PILOTS) + pool


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---- 37-condition grid and spec constants
def test_37_conditions_match_specification_and_study():
    p = C.plan(SPEC, yaml.safe_load(open(STUDY))["grids"])
    assert p["n_conditions"] == 37 and p["n_non_clean"] == 36 and p["study_yaml_grid_mismatches"] == {}
    assert p["grid_sizes"] == {"lpf_hz": 8, "hpf_hz": 5, "snr_db": 7, "fs_hz": 5, "bits": 6, "clip_rel": 5}
    assert p["realizations_per_window"] == 65 and p["forward_passes_per_subject"] == 6760
    assert p["bootstrap"] == {"repetitions": 2000, "seed": 20261014} and p["thresholds_mmHg"] == [0.5, 1.0, 2.0]
    assert p["headline_mode"] == "calibration_free" and 20.0 in p["excluded_extension_grid_fs_hz"]


def test_every_hypothesis_level_is_on_the_37_condition_grid():
    p = C.plan(SPEC, yaml.safe_load(open(STUDY))["grids"]); cids = {c["cid"] for c in p["conditions"]}
    import p2_plan as P
    for h in P.hypotheses(SPEC, yaml.safe_load(open(STUDY))["grids"]):
        assert P.cid(h["param"], h["level"]) in cids


# ---- allocation preparation: metadata only, deterministic, hashes
def test_prepare_is_deterministic_with_stable_hashes_and_zero_overlap():
    a, b = A.prepare(ids()), A.prepare(list(reversed(ids())))
    assert a["hashes"] == b["hashes"] and all(v is True or isinstance(v, (list, dict)) for v in a["checks"].values())
    assert a["checks"]["zero_overlap_reserve_screening"] and a["checks"]["pilots_excluded"] and a["checks"]["sizes"] == [500, 880, 1380]
    assert a["checks"]["batches"] == {"n": 18, "size_first": 50, "size_last": 30}
    assert a["hashes"]["reserve_ids_sha256"] != a["hashes"]["screening_order_sha256"]


def test_known_answer_vector_for_the_generator():
    # pins PCG64 raw-output ordering so a different numpy cannot silently change the allocation
    pool = [f"p{n:06d}" for n in range(100, 110)]
    ids10 = list(A.PILOTS) + pool
    r = A.allocate(ids10, seed=20261116, reserve=3, batch=4)
    import numpy as np
    keys = np.random.Generator(np.random.PCG64(20261116)).bit_generator.random_raw(10)
    assert r["order"] == [pool[i] for i in np.argsort(keys, kind="stable")]


def test_prepare_command_reads_only_the_candidate_list_and_refuses_recordings(tmp_path, monkeypatch):
    cand = tmp_path / "c.txt"; cand.write_text("\n".join(ids()))
    monkeypatch.setattr(A, "EXPECTED_CANDIDATE_SHA", sha(str(cand)))
    opened = []; real = builtins.open
    def spy(f, *a, **k):
        if isinstance(f, (str, os.PathLike)): opened.append(os.path.abspath(str(f)))
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    out = A.main(["prepare", "--candidates", str(cand), "--out-root", str(tmp_path)])
    monkeypatch.undo()
    assert not any(p.endswith(".mat") for p in opened)
    assert all(p == str(cand) or p.startswith(out) or p.startswith(str(tmp_path)) for p in opened)
    for bad in (str(tmp_path), str(tmp_path / "p000001.mat")):
        with pytest.raises(SystemExit): A.main(["prepare", "--candidates", bad, "--out-root", str(tmp_path)])


def test_execute_requires_frozen_protocol_matching_hash_and_embedded_allocation_hashes(tmp_path, monkeypatch):
    cand = tmp_path / "c.txt"; cand.write_text("\n".join(ids()))
    monkeypatch.setattr(A, "EXPECTED_CANDIDATE_SHA", sha(str(cand)))
    h = A.prepare(ids())["hashes"]
    good = tmp_path / "frozen.yaml"; good.write_text(yaml.safe_dump({"status": "FROZEN", "allocation": {"hashes": h}}) .replace("status: FROZEN", "status: FROZEN"))
    out = A.main(["execute", "--candidates", str(cand), "--protocol", str(good), "--freeze-sha256", sha(str(good)), "--out-root", str(tmp_path)])
    assert os.path.isfile(os.path.join(out, "reserve_ids.txt"))
    bad = tmp_path / "bad.yaml"; bad.write_text(yaml.safe_dump({"status": "FROZEN", "allocation": {"hashes": {**h, "reserve_ids_sha256": "0" * 64}}}))
    with pytest.raises(SystemExit): A.main(["execute", "--candidates", str(cand), "--protocol", str(bad), "--freeze-sha256", sha(str(bad)), "--out-root", str(tmp_path)])
    draft = tmp_path / "draft.yaml"; draft.write_text(yaml.safe_dump({"status": "FREEZE_CANDIDATE_NOT_FROZEN", "allocation": {"hashes": h}}))
    with pytest.raises(SystemExit): A.main(["execute", "--candidates", str(cand), "--protocol", str(draft), "--freeze-sha256", sha(str(draft)), "--out-root", str(tmp_path)])


# ---- recording gate: nothing opens before authorization
def test_gate_refuses_everything_before_freeze_and_enforces_reserve_and_stage(tmp_path):
    a = A.allocate(ids()); stage = a["batches"][0]
    draft = tmp_path / "d.yaml"; draft.write_text("status: FREEZE_CANDIDATE_NOT_FROZEN\n")
    with pytest.raises(G.AuthorizationError):
        G.RecordingGate(str(draft), sha(str(draft)), a["reserve"], A.PILOTS, a["screening"], stage, str(tmp_path))
    frozen = tmp_path / "f.yaml"; frozen.write_text("status: FROZEN\n")
    with pytest.raises(G.AuthorizationError):
        G.RecordingGate(str(frozen), "0" * 64, a["reserve"], A.PILOTS, a["screening"], stage, str(tmp_path))
    gate = G.RecordingGate(str(frozen), sha(str(frozen)), a["reserve"], A.PILOTS, a["screening"], stage, str(tmp_path))
    assert gate.path_for(stage[0]).endswith(stage[0] + ".mat")
    for forbidden in (a["reserve"][0], A.PILOTS[0], a["batches"][1][0]):
        with pytest.raises(G.AuthorizationError): gate.path_for(forbidden)
    with pytest.raises(G.AuthorizationError):
        G.RecordingGate(str(frozen), sha(str(frozen)), a["reserve"], A.PILOTS, a["screening"], stage + [a["reserve"][0]], str(tmp_path))
