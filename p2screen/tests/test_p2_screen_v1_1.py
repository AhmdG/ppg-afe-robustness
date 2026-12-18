"""Tests for runner v1.1 (batches 2-18, D-S1 single-window rule, cumulative N_target, reassess). Synthetic data only."""
import json, os

import pytest

import test_p2_screen as T
import test_p2_inspect as TI
import p2_inspect as I
import p2_screen_v1_1 as V

S = T.S


def patch_all(monkeypatch, w):
    T.patch_expected(monkeypatch, w)
    for k, v in S.EXPECTED.items():
        monkeypatch.setitem(V.EXPECTED, k, v)


def note(tmp, text="PI decisions D-S1 (single-window files) and D-S2 (batch 2 prepared)\n"):
    p = os.path.join(str(tmp), "P2_SCREEN_DECISIONS.md")
    with open(p, "x") as f:
        f.write(text)
    return p


def fill_batch(w, b, specs=None, scalar=()):
    for j, sid in enumerate(w["batches"][b - 1]):
        p = os.path.join(w["recordings_dir"], sid + ".mat")
        os.remove(p)
        if j in scalar:
            TI.write_scalar_struct(p, sid)
        else:
            kw = dict(n_windows=56, seed=1000 * b + j)
            kw.update((specs or {}).get(j, {}))
            T.Y.write_subject_h5(p, T.Y.make_subject(sid, **kw))


def vargv(cmd, w, n, batch=2, **over):
    return T.argv(cmd, w, batch=batch, **{"--decision-note": n, **over})


def runs(w, prefix):
    return [d for d in T.only_run_dir(w["out"]) if os.path.basename(d).startswith(prefix)]


def test_single_window_and_mixed_layouts(tmp_path):
    p = os.path.join(str(tmp_path), "p900001.mat")
    TI.write_scalar_struct(p, "p900001")
    r = V.screen_file(p, T.CODE, 52)
    assert r["status"] == "INELIGIBLE_SINGLE_WINDOW" and r["n_eligible_windows"] == 0 and r["n_windows"] == 1
    assert V.eligibility_state(r["status"], T.CODE.p2_rules) == "INELIGIBLE"
    p2 = os.path.join(str(tmp_path), "p900002.mat")
    TI.write_scalar_struct(p2, "p900009")
    assert V.screen_file(p2, T.CODE, 52)["status"] == "UNRESOLVED_IDENTITY_MISMATCH"
    import h5py, numpy as np
    p3 = os.path.join(str(tmp_path), "p900003.mat")
    T.Y.write_subject_h5(p3, T.Y.make_subject("p900003", n_windows=3))
    with h5py.File(p3, "a") as f:
        f["Subj_Wins"]["Extra"] = np.zeros(3)
    assert V.screen_file(p3, T.CODE, 52)["status"] == "UNRESOLVED_FORMAT"
    p4 = os.path.join(str(tmp_path), "p900004.mat")                          # normal files: identical to v1.0
    T.Y.write_subject_h5(p4, T.Y.make_subject("p900004", n_windows=54))
    assert V.screen_file(p4, T.CODE, 52) == S.screen_file(p4, T.CODE, 52)


def test_v11_refuses_batch1_and_batch2_before_batch1(tmp_path, monkeypatch):
    w = T.make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(3)})
    n = note(tmp_path)
    patch_all(monkeypatch, w)
    assert V.main(vargv("screen", w, n, batch=1)) == 2 and os.listdir(w["out"]) == []
    assert V.main(vargv("dry-run", w, n, batch=2)) == 2
    m = json.load(open(os.path.join(T.only_run_dir(w["out"])[-1], "run_manifest.json")))
    assert m["outcome"] == "REFUSED_PREFLIGHT" and "batch 1: expected exactly one" in m["stop_detail"]


def test_full_flow_batch1_inspect_reassess_batch2(tmp_path, monkeypatch):
    specs = {j: dict(n_windows=56) for j in range(50)}
    specs[10] = dict(n_windows=30)
    w = T.make_world(str(tmp_path), specs)
    sid1 = w["batches"][0][5]
    p = os.path.join(w["recordings_dir"], sid1 + ".mat")
    os.remove(p)
    TI.write_scalar_struct(p, sid1)
    fill_batch(w, 2, specs={7: dict(n_windows=20)}, scalar=(3, 40))
    n = note(tmp_path)
    patch_all(monkeypatch, w)
    # batch 1 with v1.0 -> the single-window file is UNRESOLVED_TECHNICAL, exactly as on the real data
    assert S.main(T.argv("screen", w)) == 0
    b1 = runs(w, "p2_screen_b01_screen_")[-1]
    # inspection (v1.0 runner pinned) and D-S1 re-assessment (no recording opened)
    assert I.main(TI.inspect_argv(w, b1)) == 0
    insp = runs(w, "p2_inspect_b01_")[-1]
    spy = T.Spy(monkeypatch)
    rc = V.main(["reassess", "--run-dir", b1, "--inspection-dir", insp, "--decision-note", n, "--out-root", w["out"]])
    assert rc == 0 and spy.under(w["recordings_dir"]) == set()
    monkeypatch.undo()
    patch_all(monkeypatch, w)
    ra = runs(w, "p2_reassess_b01_")[-1]
    tab = T.read_csv(os.path.join(ra, "reassessment.csv"))
    assert len(tab) == 1 and tab[0]["status_at_screening"] == "UNRESOLVED_TECHNICAL" and tab[0]["status_after_reassessment"] == "INELIGIBLE_SINGLE_WINDOW"
    assert S.verify(ra) == 0 and S.verify(b1) == 0                      # batch-1 outputs untouched
    # dry run and batch 2 with v1.1
    assert V.main(vargv("dry-run", w, n)) == 0
    spy = T.Spy(monkeypatch)
    rc = V.main(vargv("screen", w, n))
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo()
    assert rc == 0
    b2_paths = {os.path.realpath(os.path.join(w["recordings_dir"], s + ".mat")) for s in w["batches"][1]}
    assert touched == b2_paths                                            # only batch-2 files
    b2 = runs(w, "p2_screen_b02_screen_")[-1]
    m = json.load(open(os.path.join(b2, "run_manifest.json")))
    rows = T.read_csv(os.path.join(b2, "subject_status.csv"))
    st = [r["status"] for r in rows]
    assert st[3] == st[40] == "INELIGIBLE_SINGLE_WINDOW" and st[7] == "INELIGIBLE_FEWER_THAN_MIN_WINDOWS" and st.count("ELIGIBLE") == 47
    assert [int(r["screening_position"]) for r in rows] == list(range(51, 101))
    assert m["checks"]["prior_batches"]["selected_before_this_batch"] == 48     # batch 1: 50 - single-window - short
    assert m["counts"]["n_selected_cumulative"] == 95 and m["version"] == "p2_screen/1.1"
    assert m["checks"]["decision_note"]["sha256"] == T.sha(n) and V.verify(b2) == 0
    # a second batch-2 screen is refused; batch 3 would now be allowed to start (prior check passes)
    patch_all(monkeypatch, w)
    assert V.main(vargv("screen", w, n)) == 2


def test_cumulative_n_target_stop(tmp_path):
    w = T.make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(50)})
    gate = T.CODE.p2_guard.RecordingGate(w["protocol"], w["protocol_sha256"], w["reserve"], w["pilots"], w["screening"], w["batches"][0], w["recordings_dir"])
    log = S.AuditLog(os.path.join(str(tmp_path), "l.jsonl"), "x", "y")
    rows, outcome, detail, n = V.screen_batch(gate, w["batches"][0], 10, 451, T.CODE, dict(V.FROZEN_RULES), log, prior_eligible=455, positions_after_batch=0)
    assert outcome == "STOP_N_TARGET_REACHED" and n == 3 and "458" in detail
    assert sum(r["allocation_state"] == "SELECTED" for r in rows) == 3 and all(r["status"] == "NOT_ASSESSED" for r in rows[3:])


def test_prior_batch_problems_are_refused(tmp_path, monkeypatch):
    w = T.make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(50)})
    fill_batch(w, 2)
    n = note(tmp_path)
    patch_all(monkeypatch, w)
    assert S.main(T.argv("screen", w)) == 0
    b1 = runs(w, "p2_screen_b01_screen_")[-1]
    # tampered batch-1 status -> refused
    p = os.path.join(b1, "subject_status.csv")
    txt = open(p).read()
    os.chmod(p, 0o644); os.remove(p); open(p, "x").write(txt.replace("SELECTED", "EXCLUDED", 1))
    assert V.main(vargv("screen", w, n)) == 2
    m = json.load(open(os.path.join(runs(w, "p2_screen_b02_screen_")[-1], "run_manifest.json")))
    assert "does not verify" in m["stop_detail"] and m["recordings_opened"] == 0
    os.remove(p); open(p, "x").write(txt)
    # a later batch already present -> refused
    os.makedirs(os.path.join(w["out"], "p2_screen_b03_screen_20990101T000000Z_00000000"))
    assert V.main(vargv("screen", w, n)) == 2
    m = json.load(open(os.path.join(sorted(runs(w, "p2_screen_b02_screen_"))[-1], "run_manifest.json")))
    assert "in order" in m["stop_detail"]


def test_prior_batch_that_stopped_blocks_the_next(tmp_path, monkeypatch):
    specs = {j: dict(n_windows=56) for j in range(50)}
    for j in (1, 2, 3):
        specs[j] = dict(n_windows=56, subjectid="p000001")
    w = T.make_world(str(tmp_path), specs)
    n = note(tmp_path)
    patch_all(monkeypatch, w)
    assert S.main(T.argv("screen", w)) == 11
    assert V.main(vargv("dry-run", w, n)) == 2
    m = json.load(open(os.path.join(runs(w, "p2_screen_b02_dryrun_")[-1], "run_manifest.json")))
    assert "STOP_UNRESOLVED_LIMIT" in m["stop_detail"]


def test_decision_note_must_cite_both_decisions(tmp_path, monkeypatch):
    w = T.make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(3)})
    n = note(tmp_path, "only D-S1\n")
    patch_all(monkeypatch, w)
    assert V.main(vargv("dry-run", w, n)) == 2
    m = json.load(open(os.path.join(T.only_run_dir(w["out"])[-1], "run_manifest.json")))
    assert "decision note" in m["stop_detail"]
