"""Tests for p2_execute.py / p2_analyze.py on synthetic data only: a synthetic screening world whose protocol copy sets
N_target = 3, a synthetic cohort record, fake predictors (and, separately, random-weight checkpoints through the real
model-loading path). No real recording, cohort list or model is used."""
import json, os, sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
P2EXEC = os.path.dirname(HERE)
I2 = os.path.dirname(P2EXEC)
sys.path[:0] = [P2EXEC, os.path.join(I2, "p2screen", "tests"), os.path.join(I2, "p2screen")]

import test_p2_screen as T                      # noqa: E402
import test_p2_screen_v1_1 as TV                # noqa: E402
import test_p2_cohort_record as TC              # noqa: E402
import p2_cohort_record as CR                   # noqa: E402
import p2_execute as E                          # noqa: E402
import p2_analyze as AN                         # noqa: E402

S = T.S


def fake_factory(code, ex, a):
    f = {"SBP": lambda arr: 120.0 + 40.0 * np.asarray(arr)[:, :200].mean(1) - 10.0 * np.asarray(arr).std(1),
         "DBP": lambda arr: 70.0 + 20.0 * np.asarray(arr)[:, 600:800].mean(1)}
    return f, {"fingerprints": {"SBP": "fake", "DBP": "fake"}, "device": "fake"}


def world(tmp, monkeypatch, n_target=3):
    w = TC.small_target_world(tmp, monkeypatch, n_target=n_target)
    assert S.main(T.argv("screen", w)) == 10                                  # target reached in batch 1
    assert CR.main(TC.cr_argv(w)) == 0
    w["cohort"] = TV.runs(w, "p2_cohort_record_")[-1]
    comp = os.path.join(str(tmp), "P2_SCREENING_COMPLETION_RECORD.md")
    open(comp, "x").write("synthetic completion record, signed\n")
    w["completion"] = comp
    monkeypatch.setitem(E.EXPECTED, "completion_record_sha256", T.sha(comp))
    monkeypatch.setitem(E.EXPECTED, "selected_cohort_sha256", T.sha(os.path.join(w["cohort"], "selected_cohort.txt")))
    monkeypatch.setattr(AN, "EXPECTED_COHORT", E.EXPECTED["selected_cohort_sha256"])
    monkeypatch.setattr(AN, "EXPECTED_PROTOCOL", w["protocol_sha256"])
    w["exec_out"] = os.path.join(str(tmp), "runs_p2_execution")
    os.makedirs(w["exec_out"])
    note = os.path.join(str(tmp), "P2_EXECUTION_FREEZE.md")
    open(note, "x").write("execution freeze\n" + "\n".join(E.runner_files().values()) + "\n")
    w["exec_note"] = note
    return w


def eargv(cmd, w, **over):
    d = {"--protocol": w["protocol"], "--freeze-sha256": w["protocol_sha256"], "--freeze-record": w["freeze_record"],
         "--allocation-dir": w["allocation_dir"], "--exp1-frozen": w["exp1"], "--p2plan-dir": T.P2PLAN,
         "--p2screen-dir": os.path.join(I2, "p2screen"), "--pkg-root": T.PKG, "--recordings-dir": w["recordings_dir"],
         "--cohort-record": w["cohort"], "--completion-record": w["completion"], "--models-dir": os.path.join(w["root"], "models"),
         "--out-root": w["exec_out"]}
    if cmd == "run":
        d["--exec-note"] = w["exec_note"]
    d.update(over)
    out = [cmd]
    for k, v in d.items():
        if v is not None:
            out += [k, v]
    return out


def folders(w, prefix):
    return sorted(os.path.join(w["exec_out"], d) for d in os.listdir(w["exec_out"]) if d.startswith(prefix))


def man(d):
    return json.load(open(os.path.join(d, "run_manifest.json")))


def test_settings_follow_the_frozen_protocol():
    import yaml
    V = E.load_screen_module(os.path.join(I2, "p2screen"))
    code = V.Code(T.P2PLAN, T.PKG)
    ex = E.Exec(V, code, T.PKG, yaml.safe_load(open(T.REAL_PROTOCOL)))
    assert len(ex.conditions) == 37 and sum(c.n_reps for c in ex.conditions) == 65
    assert ex.study["afe"]["seed_mode"] == "spec_literal" and ex.study["afe"]["noise_reference"] == "subject"
    assert ex.study["calibration"]["max_query_segments_per_subject"] == 50 and ex.study["metrics"]["bootstrap_seed"] == 20261014


def test_categories():
    assert AN.categorize(-0.5, 0.99) == "confirmed"
    assert AN.categorize(0.2, 1.0) == "inconclusive"
    assert AN.categorize(1.0, 2.5) == "evidence_against_preservation"
    assert AN.categorize(float("nan"), 0.1) == "not_evaluable"


def test_full_chain_dry_run_partial_continue_assemble_analyze(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch)
    cohort = open(os.path.join(w["cohort"], "selected_cohort.txt")).read().split()
    assert len(cohort) == 3
    cohort_paths = {os.path.realpath(os.path.join(w["recordings_dir"], s + ".mat")) for s in cohort}
    # dry run: no recording opened
    spy = T.Spy(monkeypatch)
    rc = E.main(eargv("dry-run", w), predictor_factory=fake_factory)
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo(); w = _repatch(w, monkeypatch)
    assert rc == 0 and touched == set()
    d0 = folders(w, "p2_exec_dryrun_")[-1]
    assert man(d0)["outcome"] == "DRY_RUN_OK" and man(d0)["checks"]["synthetic_subject"]["rows"] == E.ROWS_PER_SUBJECT
    # run 2 subjects -> PARTIAL
    spy = T.Spy(monkeypatch)
    rc = E.main(eargv("run", w, **{"--max-subjects": "2"}), predictor_factory=fake_factory)
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo(); w = _repatch(w, monkeypatch)
    assert rc == 3 and touched <= cohort_paths and len(touched) == 2
    r1 = folders(w, "p2_exec_run_")[-1]
    assert man(r1)["outcome"] == "PARTIAL" and man(r1)["recordings_opened"] == 2 and E.verify_run(E.load_screen_module(os.path.join(I2, "p2screen")), r1)
    # a fresh run that ignores the chain is refused, nothing opened
    assert E.main(eargv("run", w), predictor_factory=fake_factory) == 2
    assert man(folders(w, "p2_exec_run_")[-1])["recordings_opened"] == 0
    # continue -> COMPLETE
    assert E.main(eargv("run", w, **{"--continue-from": r1}), predictor_factory=fake_factory) == 0
    r2 = [d for d in folders(w, "p2_exec_run_") if man(d)["outcome"] == "COMPLETE"][-1]
    assert man(r2)["subjects_this_run"] == 1 and man(r2)["chain"] == [os.path.basename(r1)]
    # assemble
    asm_argv = ["assemble", "--p2screen-dir", os.path.join(I2, "p2screen"), "--last-run", r2, "--cohort-record", w["cohort"],
                "--completion-record", w["completion"], "--out-root", w["exec_out"]]
    assert E.main(asm_argv) == 0
    asm = folders(w, "p2_exec_assembled_")[-1]
    import pandas as pd
    pred = pd.read_csv(os.path.join(asm, "predictions.csv"))
    assert len(pred) == 3 * E.ROWS_PER_SUBJECT and list(pred.subject.unique()) == cohort and pred.cid.nunique() == 37
    assert pred.SBP_hat.notna().all() and set(pred.role) == {"cal", "cal_rep", "query"}
    # analysis
    rc = AN.main(["--assembled", asm, "--protocol", w["protocol"], "--pkg-root", T.PKG, "--p2screen-dir", os.path.join(I2, "p2screen"),
                  "--out-root", w["exec_out"]])
    assert rc == 0
    an = folders(w, "p2_analysis_")[-1]
    hyp = pd.read_csv(os.path.join(an, "hypotheses.csv"))
    assert len(hyp) == 12 and set(hyp.category) <= {"confirmed", "inconclusive", "evidence_against_preservation"}
    assert set(zip(hyp.target, hyp.cid)) == {("SBP", "lpf_hz=4"), ("SBP", "hpf_hz=0.1"), ("SBP", "snr_db=15"), ("SBP", "fs_hz=25"),
                                            ("SBP", "bits=5"), ("SBP", "clip_rel=0.8"), ("DBP", "lpf_hz=4"), ("DBP", "hpf_hz=0.25"),
                                            ("DBP", "snr_db=10"), ("DBP", "fs_hz=25"), ("DBP", "bits=4"), ("DBP", "clip_rel=0.7")}
    assert (hyp.n_subjects == 3).all() and S.verify(an) == 0
    # assembling or running again is refused (no overwrite, chain complete)
    assert E.main(eargv("run", w), predictor_factory=fake_factory) == 2


def _repatch(w, monkeypatch):
    TV.patch_all(monkeypatch, w)
    for mod in (S, TV.V):
        monkeypatch.setitem(mod.FROZEN_RULES, "N_target", 3)
    import p2_access_audit as AA
    for fn in AA.LIST_SHA:
        monkeypatch.setitem(AA.LIST_SHA, fn, T.sha(os.path.join(w["allocation_dir"], fn)))
    monkeypatch.setitem(E.EXPECTED, "completion_record_sha256", T.sha(w["completion"]))
    monkeypatch.setitem(E.EXPECTED, "selected_cohort_sha256", T.sha(os.path.join(w["cohort"], "selected_cohort.txt")))
    monkeypatch.setattr(AN, "EXPECTED_COHORT", E.EXPECTED["selected_cohort_sha256"])
    monkeypatch.setattr(AN, "EXPECTED_PROTOCOL", w["protocol_sha256"])
    return w


def test_refusals(tmp_path, monkeypatch):
    w = world(tmp_path, monkeypatch)
    # note without the code hashes
    bad_note = os.path.join(str(tmp_path), "bad_note.md")
    open(bad_note, "x").write("no hashes\n")
    assert E.main(eargv("run", w, **{"--exec-note": bad_note}), predictor_factory=fake_factory) == 2
    m = man(folders(w, "p2_exec_run_")[-1])
    assert "execution-freeze note" in m["detail"] and m["recordings_opened"] == 0
    # a cohort recording changed after screening -> stop at that subject
    cohort = open(os.path.join(w["cohort"], "selected_cohort.txt")).read().split()
    p = os.path.join(w["recordings_dir"], cohort[0] + ".mat")
    import h5py
    with h5py.File(p, "a") as f:
        f.attrs["touched"] = 1
    assert E.main(eargv("run", w), predictor_factory=fake_factory) == 2
    m = man(folders(w, "p2_exec_run_")[-1])
    assert m["outcome"] == "STOP_UNEXPECTED" and "hash differs from screening" in m["detail"] and m["subjects_this_run"] == 0
    # wrong signed cohort hash
    monkeypatch.setitem(E.EXPECTED, "selected_cohort_sha256", "0" * 64)
    assert E.main(eargv("dry-run", w), predictor_factory=fake_factory) == 2


def test_real_model_loading_path_with_random_checkpoints(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from pulsedb_afe.models.resnet18_architecture import PulseDBResNet1D
    import pulsedb_afe.models.identity as ident
    import yaml
    md = tmp_path / "models"
    md.mkdir()
    fps = {}
    for t in ("SBP", "DBP"):
        torch.manual_seed(1 if t == "SBP" else 2)
        p = md / f"pulsedb_ppgonly_resnet18_{t.lower()}.pt"
        torch.save({"input_channels": 1, "state_dict": PulseDBResNet1D(in_channels=1, num_outputs=1).state_dict()}, p)
        fps[t] = T.sha(str(p))
        monkeypatch.setitem(E.EXPECTED, f"model_{t}", fps[t])
    monkeypatch.setattr(ident, "expected_hashes", lambda cfg: dict(fps))
    V = E.load_screen_module(os.path.join(I2, "p2screen"))
    code = V.Code(T.P2PLAN, T.PKG)
    ex = E.Exec(V, code, T.PKG, yaml.safe_load(open(T.REAL_PROTOCOL)))
    preds, meta = E.load_predictors(code, ex, str(md), "cpu")
    out = preds["SBP"](np.random.default_rng(0).random((5, 1250)).astype(np.float32))
    assert out.shape == (5,) and meta["identity"]["SBP"]["ok"] and meta["device"] == "cpu"
    monkeypatch.setitem(E.EXPECTED, "model_DBP", "0" * 64)                      # wrong model -> refused before loading
    with pytest.raises(E.Refused):
        E.load_predictors(code, ex, str(md), "cpu")
