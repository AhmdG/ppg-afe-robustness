"""p2_access_audit: back-to-back batches are not flagged; stray reads and modifications are. Synthetic data only."""
import os

import test_p2_screen as T
import test_p2_screen_v1_1 as TV
import p2_access_audit as AA
import p2_screen_v1_1 as V

S = T.S


def test_back_to_back_batches_clean_then_stray_read_and_modification_flagged(tmp_path, monkeypatch):
    w = T.make_world(str(tmp_path), {j: dict(n_windows=56) for j in range(50)})
    TV.fill_batch(w, 2)
    old = 1700000000.0
    for n in os.listdir(w["recordings_dir"]):
        p = os.path.join(w["recordings_dir"], n)
        os.utime(p, (old, old))
    n = TV.note(tmp_path)
    TV.patch_all(monkeypatch, w)
    hashes = {fn: T.sha(os.path.join(w["allocation_dir"], fn)) for fn in AA.LIST_SHA}
    assert S.main(T.argv("screen", w)) == 0
    assert V.main(TV.vargv("screen", w, n)) == 0                          # batch 2 immediately after batch 1
    b2 = TV.runs(w, "p2_screen_b02_screen_")[-1]
    assert V.atime_check(b2, w["recordings_dir"]) in (0, 2)              # the old check may or may not flag here
    res, rc = AA.audit(w["allocation_dir"], w["recordings_dir"], w["out"], list_sha=hashes)
    if sum(res["accessed_since_by_category"].values()) == 0:
        import pytest
        pytest.skip("filesystem does not update access times")
    assert rc == 0 and res["accessed_since_by_category"] == {"batch01": 50, "batch02": 50} and res["unexpected"] == []
    with open(os.path.join(w["recordings_dir"], w["reserve"][0] + ".mat"), "rb") as f:      # stray read of a reserve file
        f.read()
    res, rc = AA.audit(w["allocation_dir"], w["recordings_dir"], w["out"], list_sha=hashes)
    assert rc == 2 and res["unexpected"][0][:2] == ("READ_NOT_BY_SCREENING", "RESERVE")
    p = os.path.join(w["recordings_dir"], w["batches"][0][0] + ".mat")                       # metadata change of a screened file
    os.chmod(p, 0o600)
    res, rc = AA.audit(w["allocation_dir"], w["recordings_dir"], w["out"], list_sha=hashes)
    assert rc == 2 and any(u[0] == "MODIFIED" and u[1] == "batch01" for u in res["unexpected"])
