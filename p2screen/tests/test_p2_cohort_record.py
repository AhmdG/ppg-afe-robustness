"""p2_cohort_record on a synthetic study whose protocol copy sets N_target = 60, so the target is reached in batch 2.
Synthetic data only."""
import json, os

import test_p2_screen as T
import test_p2_inspect as TI
import test_p2_screen_v1_1 as TV
import p2_access_audit as AA
import p2_cohort_record as CR
import p2_inspect as I
import p2_screen_v1_1 as V

S = T.S


def small_target_world(tmp, monkeypatch, n_target=60):
    w = T.make_world(str(tmp), {j: dict(n_windows=56) for j in range(50)})
    sid1 = w["batches"][0][5]
    p = os.path.join(w["recordings_dir"], sid1 + ".mat")
    os.remove(p)
    TI.write_scalar_struct(p, sid1)
    TV.fill_batch(w, 2, scalar=(2,))
    txt = open(w["protocol"]).read()
    assert txt.count("N_target: 458") == 1
    os.remove(w["protocol"])
    open(w["protocol"], "x").write(txt.replace("N_target: 458", f"N_target: {n_target}"))
    w["protocol_sha256"] = T.sha(w["protocol"])
    mp = os.path.join(w["allocation_dir"], "p2_allocation_manifest.json")
    m = json.load(open(mp)); m["protocol_sha256"] = w["protocol_sha256"]
    os.remove(mp); json.dump(m, open(mp, "x"))
    os.remove(w["freeze_record"])
    open(w["freeze_record"], "x").write(f"status: FROZEN\nprotocol {w['protocol_sha256']}\n")
    w["freeze_record_sha256"] = T.sha(w["freeze_record"])
    TV.patch_all(monkeypatch, w)
    for mod in (S, V):
        monkeypatch.setitem(mod.FROZEN_RULES, "N_target", n_target)
    for fn in AA.LIST_SHA:
        monkeypatch.setitem(AA.LIST_SHA, fn, T.sha(os.path.join(w["allocation_dir"], fn)))
    return w


def cr_argv(w):
    return ["--protocol", w["protocol"], "--allocation-dir", w["allocation_dir"], "--recordings-dir", w["recordings_dir"],
            "--runs-root", w["out"], "--out-root", w["out"]]


def test_cohort_record_end_to_end_and_refusals(tmp_path, monkeypatch):
    w = small_target_world(tmp_path, monkeypatch)
    n = TV.note(tmp_path)
    assert S.main(T.argv("screen", w)) == 0                                      # 49 eligible + 1 unresolved
    b1 = TV.runs(w, "p2_screen_b01_screen_")[-1]
    assert I.main(TI.inspect_argv(w, b1)) == 0
    insp = TV.runs(w, "p2_inspect_b01_")[-1]
    assert V.main(["reassess", "--run-dir", b1, "--inspection-dir", insp, "--decision-note", n, "--out-root", w["out"]]) == 0
    assert V.main(TV.vargv("screen", w, n)) == 10                                # reaches 60 in batch 2
    b2 = TV.runs(w, "p2_screen_b02_screen_")[-1]
    spy = T.Spy(monkeypatch)
    rc = CR.main(cr_argv(w))
    touched = spy.under(w["recordings_dir"])
    monkeypatch.undo()
    assert rc == 0 and touched == set()                                          # no recording opened
    out = TV.runs(w, "p2_cohort_record_")[-1]
    assert S.verify(out) == 0
    sel = open(os.path.join(out, "selected_cohort.txt")).read().split()
    b1_ids, b2_ids = w["batches"][0], w["batches"][1]
    want = [s for j, s in enumerate(b1_ids) if j != 5] + [s for j, s in enumerate(b2_ids) if j != 2][:11]
    assert sel == want                                                           # first 60 eligible in screening order
    rows = T.read_csv(os.path.join(out, "final_status.csv"))
    r5 = [r for r in rows if r["subject_id"] == b1_ids[5]][0]
    assert r5["status_at_screening"] == "UNRESOLVED_TECHNICAL" and r5["final_status"] == "INELIGIBLE_SINGLE_WINDOW" and r5["reassessed_by"]
    fl = T.read_csv(os.path.join(out, "screening_flow.csv"))[-1]
    assert fl["batch"] == "total" and fl["ELIGIBLE"] == "60" and fl["SELECTED"] == "60" and fl["INELIGIBLE_SINGLE_WINDOW"] == "2"
    assert fl["UNRESOLVED"] == "0" and int(fl["NOT_ASSESSED"]) == 50 - 12 and fl["positions"] == "100"
    md = open(os.path.join(out, "P2_SCREENING_COMPLETION_RECORD_DRAFT.md")).read()
    assert "N_target = 60" in md and "Sign-off" in md
    for f in os.listdir(out):
        txt = open(os.path.join(out, f)).read()
        assert "987.654" not in txt and "876.543" not in txt
    # refusals: tampered batch-2 status; an extra screen run after the stopping batch
    TV.patch_all(monkeypatch, w)
    for mod in (S, V):
        monkeypatch.setitem(mod.FROZEN_RULES, "N_target", 60)
    for fn in AA.LIST_SHA:
        monkeypatch.setitem(AA.LIST_SHA, fn, T.sha(os.path.join(w["allocation_dir"], fn)))
    os.makedirs(os.path.join(w["out"], "p2_screen_b03_screen_20990101T000000Z_00000000"))
    assert CR.main(cr_argv(w)) == 2
    os.rmdir(os.path.join(w["out"], "p2_screen_b03_screen_20990101T000000Z_00000000"))
    p = os.path.join(b2, "subject_status.csv")
    txt = open(p).read()
    os.chmod(p, 0o644); os.remove(p); open(p, "x").write(txt.replace("SELECTED", "EXCLUDED", 1))
    assert CR.main(cr_argv(w)) == 2
