"""Tests for p2_inspect.py on synthetic data only. Reproduces the batch-1 UNRESOLVED_TECHNICAL pattern with a synthetic
single-window file in the MATLAB v7.3 scalar-struct layout (fields stored directly, no object references)."""
import json, os

import numpy as np

import test_p2_screen as T          # same folder; provides the synthetic world helpers
S = T.S
import p2_inspect as I              # noqa: E402


def write_scalar_struct(path, sid, sbp=T.Y.SENTINEL_SBP):
    import h5py
    with h5py.File(path, "x") as f:
        g = f.create_group("Subj_Wins")
        g["PPG_Record"] = np.random.default_rng(0).random((1250, 1))
        g["T"] = (np.arange(1250.0) / 125).reshape(-1, 1)
        g["PPG_F"] = np.random.default_rng(1).random((1250, 1))
        g["SegSBP"] = np.array([[sbp]])
        g["SegDBP"] = np.array([[T.Y.SENTINEL_DBP]])
        g["IncludeFlag"] = np.array([[1.0]])
        g["SubjectID"] = np.array([[ord(c)] for c in sid], dtype=np.uint16)
        g["CaseID"] = np.array([[ord(c)] for c in "c4321"], dtype=np.uint16)


def world_with_scalar(tmp, pos=5):
    w = T.make_world(str(tmp), {j: dict(n_windows=56) for j in range(50)})
    sid = w["batches"][0][pos]
    p = os.path.join(w["recordings_dir"], sid + ".mat")
    os.remove(p)
    write_scalar_struct(p, sid)
    return w, sid


def inspect_argv(w, run):
    a = T.argv("x", w)[1:]
    a = [x for i, x in enumerate(a) if not (a[i] == "--batch" or (i > 0 and a[i - 1] == "--batch"))]
    return ["--run-dir", run] + a


def test_scalar_struct_reproduces_the_batch1_error_and_inspection_explains_it(tmp_path, monkeypatch, capsys):
    w, sid = world_with_scalar(tmp_path)
    T.patch_expected(monkeypatch, w)
    assert S.main(T.argv("screen", w)) == 0
    run = [d for d in T.only_run_dir(w["out"]) if "_screen_" in d][-1]
    rows = T.read_csv(os.path.join(run, "subject_status.csv"))
    bad = [r for r in rows if r["subject_id"] == sid][0]
    assert bad["status"] == "UNRESOLVED_TECHNICAL" and bad["n_windows"] == "1250"
    assert "index 7 is out of bounds for array with size 7" in bad["detail"]          # same message as on the real file
    spy = T.Spy(monkeypatch)
    rc = I.main(inspect_argv(w, run))
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo()
    assert rc == 0 and touched == {os.path.realpath(os.path.join(w["recordings_dir"], sid + ".mat"))}
    out = [d for d in T.only_run_dir(w["out"]) if os.path.basename(d).startswith("p2_inspect_b01_")][-1]
    res = json.load(open(os.path.join(out, "inspection.json")))
    assert len(res) == 1
    r = res[0]
    assert r["layout"] == "SCALAR_STRUCT_NO_REFERENCES" and r["n_windows_implied"] == 1
    assert r["samples_per_signal_field"] == {"PPG_Record": 1250, "T": 1250, "PPG_F": 1250}
    assert r["subjectid_matches_filename"] is True and r["caseid_pattern_ok"] is True and r["file_hash_unchanged"] is True
    for n in os.listdir(out):                                  # no label value ever written
        txt = open(os.path.join(out, n)).read()
        assert "987.654" not in txt and "876.543" not in txt
    assert S.verify(out) == 0
    console = capsys.readouterr().out
    assert sid not in console.split("Run folder:")[0]          # identifiers masked on the console
    assert S.verify(run) == 0                                  # the screening run itself is untouched


def test_normal_files_show_reference_layout(tmp_path):
    p = tmp_path / "p900001.mat"
    T.Y.write_subject_h5(str(p), T.Y.make_subject("p900001", n_windows=5))
    r = I.inspect_file(str(p), "p900001", T.CODE.p2_case_label_check.decode, T.CODE.overlap.person_id, T.CODE.p2_rules.CASE_RE)
    assert r["layout"] == "STRUCT_ARRAY_REFERENCES" and r["n_windows_implied"] == 5


def test_refuses_a_tampered_run_folder(tmp_path, monkeypatch):
    w, sid = world_with_scalar(tmp_path)
    T.patch_expected(monkeypatch, w)
    assert S.main(T.argv("screen", w)) == 0
    run = [d for d in T.only_run_dir(w["out"]) if "_screen_" in d][-1]
    p = os.path.join(run, "subject_status.csv")
    txt = open(p).read().replace("UNRESOLVED_TECHNICAL", "ELIGIBLE")
    os.remove(p)
    open(p, "x").write(txt)
    import pytest
    with pytest.raises(SystemExit):
        I.main(inspect_argv(w, run))
    assert not any(os.path.basename(d).startswith("p2_inspect_") for d in T.only_run_dir(w["out"]))
