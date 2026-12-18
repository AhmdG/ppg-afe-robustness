"""sweep.main() end to end with a stubbed torch / model layer and synthetic subjects: hash gate, manifest,
resume guard, S6 filter, subject_status / subject_reference outputs.  (The real torch path is exercised by the
full run on your machine.)"""
import copy, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd, pytest, yaml
from pulsedb_afe.tests.test_sweep_synthetic import FakeMat, PRED
from pulsedb_afe import __version__
from pulsedb_afe.experiments import sweep
from pulsedb_afe.experiments.sensitivity import build_sensitivity_study
from pulsedb_afe.models.identity import ModelIdentityError, expected_hashes

CFGDIR = Path(__file__).resolve().parents[1] / "config"
REF = yaml.safe_load(open(CFGDIR / "reference.yaml"))
EXP = expected_hashes(REF)
SIZES = {"fA.mat": ("sA", 14), "fB.mat": ("sB", 8)}          # sB has only 8 eligible segments


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "PulseDB_v2_context_audit_full").mkdir(parents=True); (root / "pulsedb_outputs").mkdir()
    man, ver, e0, row = [], [], [], 0
    for f, (name, n) in SIZES.items():
        for i in range(1, n + 1):
            man.append(dict(subset_row_0based=row, has_both_context=1, subject_filename=f, Subj_Name=name, segment_index_python_0based=i))
            ver.append(dict(subset_row_0based=row, **{"pass": 1}, raw_filter_normalize_rmse=1e-9))
            e0.append(dict(record_index=row, SBP_true=110 + 5 * np.sin(i), DBP_true=70 + 3 * np.cos(i))); row += 1
    pd.DataFrame(man).to_csv(root / "PulseDB_v2_context_audit_full/context_eligibility_manifest.csv", index=False)
    pd.DataFrame(ver).to_csv(root / "PulseDB_v2_context_audit_full/context_reconstruction_check.csv", index=False)
    pd.DataFrame(e0).to_csv(root / "pulsedb_outputs/e0_predictions.csv", index=False)

    state = {"sha": dict(EXP)}
    mods = {
        "torch": types.ModuleType("torch"),
        "pulsedb_afe.models.checkpoint_loader": types.SimpleNamespace(
            load_frozen=lambda t, ck, dev: t, sha256=lambda ck: state["sha"]["SBP" if "sbp" in str(ck) else "DBP"]),
        "pulsedb_afe.models.predict": types.SimpleNamespace(predict=lambda m, arr, b, d: PRED[m](arr)),
        "pulsedb_afe.models.runtime": types.SimpleNamespace(configure_runtime=lambda *a: None, resolve_device=lambda d: "cpu"),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    import pulsedb_afe.data.subject_mat as sm
    monkeypatch.setattr(sm, "SubjectMat", lambda path, max_cache=0: _Ctx(FakeMat(SIZES[Path(path).name][1] + 2)))

    study = yaml.safe_load(open(CFGDIR / "study.yaml")); study["calibration"]["max_query_segments_per_subject"] = 5
    p = tmp_path / "study.yaml"; p.write_text(yaml.safe_dump(study))
    return types.SimpleNamespace(root=root, study=study, study_path=p, state=state, tmp=tmp_path)


class _Ctx:
    def __init__(self, m): self.m = m
    def __enter__(self): return self.m
    def __exit__(self, *a): return False


def go(w, out, *extra, study_path=None):
    return sweep.main(["--data-dir", str(w.root), "--study", str(study_path or w.study_path), "--out-dir", str(w.tmp / out),
                       "--only", "snr_db,bits", *extra])


def test_full_run_writes_manifest_and_side_files(world):
    assert go(world, "r") == 0
    o = world.tmp / "r"
    man = json.loads((o / "run_manifest.json").read_text())
    assert man["checkpoints_match_spec"] is True and man["package_version"] == __version__ and man["seed_mode"] == "legacy_masked"
    assert man["subjects_selected"] == ["sA", "sB"] and man["only"] == ["snr_db", "bits"]
    assert man["predictions_csv_sha256"] and "finished_utc" in man and len(man["code_sha256"]) == 64
    assert man["model_identity"]["SBP"]["ok"] and yaml.safe_load(man["study_yaml"])["grids"]["bits"] == [12, 10, 8, 6, 5, 4]
    st = pd.read_csv(o / "subject_status.csv"); assert dict(zip(st.subject, st.status)) == {"sA": "written", "sB": "written"}
    ref = pd.read_csv(o / "subject_reference.csv"); assert list(ref.columns) == sweep.REF_COLS and len(ref) == 2
    meta = json.loads((o / "run_meta.json").read_text()); assert meta["package_version"] == __version__ and meta["seed_mode"] == "legacy_masked"
    assert pd.read_csv(o / "predictions.csv").subject.nunique() == 2


def test_hash_mismatch_aborts_before_any_output_unless_allowed(world):
    world.state["sha"]["DBP"] = "f" * 64
    with pytest.raises(ModelIdentityError, match="DBP"):
        go(world, "bad")
    assert not (world.tmp / "bad" / "predictions.csv").exists() and not (world.tmp / "bad" / "run_manifest.json").exists()
    assert go(world, "ok", "--allow-hash-mismatch") == 0
    man = json.loads((world.tmp / "ok" / "run_manifest.json").read_text())
    assert man["checkpoints_match_spec"] is False and man["hash_mismatch_allowed"] is True and not man["model_identity"]["DBP"]["ok"]


def test_s6_run_drops_small_subject_and_records_it(world):
    s6 = build_sensitivity_study(world.study, "S6"); p = world.tmp / "s6.yaml"; p.write_text(yaml.safe_dump(s6))
    assert go(world, "s6", study_path=p) == 0
    o = world.tmp / "s6"
    st = pd.read_csv(o / "subject_status.csv"); assert dict(zip(st.subject, st.status)) == {"sA": "written", "sB": "below_min_eligible"}
    assert set(pd.read_csv(o / "predictions.csv").subject) == {"sA"} and set(pd.read_csv(o / "subject_reference.csv").subject) == {"sA"}
    assert json.loads((o / "run_meta.json").read_text())["stats"]["subject_below_min_eligible"] == 1


def test_resume_skips_done_subjects_and_refuses_changed_settings(world):
    assert go(world, "res", "--max-subjects", "1") == 0
    assert set(pd.read_csv(world.tmp / "res" / "predictions.csv").subject) == {"sA"}
    assert go(world, "res", "--resume") == 0
    d = pd.read_csv(world.tmp / "res" / "predictions.csv"); assert set(d.subject) == {"sA", "sB"} and not d.duplicated(["cid", "rep", "subject", "segment_index", "role"]).any()
    s4 = build_sensitivity_study(world.study, "S4"); p = world.tmp / "s4.yaml"; p.write_text(yaml.safe_dump(s4))
    with pytest.raises(SystemExit, match="refusing --resume"):
        go(world, "res", "--resume", study_path=p)


def test_non_resume_rerun_overwrites_side_files(world):
    go(world, "again"); n1 = len(pd.read_csv(world.tmp / "again" / "subject_status.csv"))
    go(world, "again"); assert len(pd.read_csv(world.tmp / "again" / "subject_status.csv")) == n1 == 2


def test_spec_literal_seed_mode_is_recorded_and_changes_only_noise(world):
    lit = copy.deepcopy(world.study); lit["afe"]["seed_mode"] = "spec_literal"
    p = world.tmp / "lit.yaml"; p.write_text(yaml.safe_dump(lit))
    go(world, "leg"); go(world, "lit", study_path=p)
    assert json.loads((world.tmp / "lit" / "run_manifest.json").read_text())["seed_mode"] == "spec_literal"
    a, b = (pd.read_csv(world.tmp / d / "predictions.csv") for d in ("leg", "lit"))
    nz = lambda d: d[d.param != "snr_db"].SBP_hat.to_numpy()
    assert np.array_equal(nz(a), nz(b))


def test_preview_s6_and_standalone_subject_reference(world):
    from pulsedb_afe.experiments import sensitivity as S, subject_reference as SR
    r = S.preview_s6(world.root, CFGDIR / "reference.yaml", floor=10)
    assert r["n_subjects"] == 2 and r["below_floor"] == {"sB": 8} and r["s6_is_identity"] is False and r["min_count"] == 8
    assert S.preview_s6(world.root, CFGDIR / "reference.yaml", floor=8)["s6_is_identity"] is True
    out = world.tmp / "sref.csv"
    assert SR.main(["--data-dir", str(world.root), "--out", str(out)]) == 0
    t = pd.read_csv(out); assert list(t.columns) == sweep.REF_COLS and set(t.subject) == {"sA", "sB"}
    # identical to what the sweep writes for the same subjects
    go(world, "cmp"); s = pd.read_csv(world.tmp / "cmp" / "subject_reference.csv")
    pd.testing.assert_frame_equal(t.sort_values("subject").reset_index(drop=True), s.sort_values("subject").reset_index(drop=True))
