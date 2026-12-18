"""Synthetic tests for p3_make_order (no real identifiers, no recordings)."""
import json, os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import p3_make_order as M


def synth():
    ids = [f"p{i:06d}" for i in range(1, 1386)]
    pilots = ids[:5]
    rest = ids[5:]
    return rest[:500], rest[500:1380], pilots


def test_pool_composition_and_checks():
    res, scr, pil = synth()
    r = M.make_order(res, scr, pil, seed=20261210)
    assert r["counts"]["pool"] == 580 and r["counts"]["batches_of_50"] == 12 and r["counts"]["last_batch_size"] == 30
    assert set(r["order"]) == set(res) | set(scr[800:])
    assert not set(r["order"]) & set(scr[:800]) and not set(r["order"]) & set(pil)
    assert all(r["checks"].values())


def test_deterministic_and_seed_dependent():
    res, scr, pil = synth()
    a = M.make_order(res, scr, pil, seed=20261210)["order"]
    b = M.make_order(list(reversed(res)), scr, pil, seed=20261210)["order"]
    c = M.make_order(res, scr, pil, seed=20261203 + 10)["order"]
    assert a == b and a != c


def test_used_seeds_refused():
    res, scr, pil = synth()
    for s in (20261014, 20261018, 20261116, 20261124, 20261201, 20261205):
        with pytest.raises(ValueError):
            M.make_order(res, scr, pil, seed=s)


def test_overlap_and_bad_ids_refused():
    res, scr, pil = synth()
    with pytest.raises(ValueError):
        M.make_order(res[:-1] + [scr[0]], scr, pil)      # reserve overlaps screening
    with pytest.raises(ValueError):
        M.make_order(res, scr[:-1] + [pil[0]], pil)       # pilot in the unscreened tail
    with pytest.raises(ValueError):
        M.make_order(res[:-1] + ["x123"], scr, pil)


def test_main_refuses_hash_mismatch_and_writes_nothing(tmp_path):
    res, scr, pil = synth()
    d = tmp_path / "alloc"; d.mkdir()
    for n, seq in (("reserve_ids.txt", res), ("screening_order.txt", scr), ("pilots.txt", pil)):
        (d / n).write_text(M.render(seq))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        M.main(["--alloc-dir", str(d), "--out-root", str(out)])
    assert "REFUSED" in str(e.value) and not out.exists()


def test_main_end_to_end_with_patched_hashes(tmp_path, monkeypatch, capsys):
    res, scr, pil = synth()
    d = tmp_path / "alloc"; d.mkdir()
    for n, seq in (("reserve_ids.txt", res), ("screening_order.txt", scr), ("pilots.txt", pil)):
        (d / n).write_text(M.render(seq))
    monkeypatch.setattr(M, "EXPECTED", {n: M.sha256_file(d / n) for n in M.EXPECTED})
    out = M.main(["--alloc-dir", str(d), "--out-root", str(tmp_path / "out")])
    meta = json.load(open(os.path.join(out, "p3_order_manifest.json")))
    assert meta["counts"]["pool"] == 580 and meta["recordings_accessed"] == 0
    assert meta["p3_screening_order_sha256"] == M.sha256_file(os.path.join(out, "p3_screening_order.txt"))
    printed = capsys.readouterr().out
    assert not any(x in printed for x in res[:3] + scr[800:803])   # no identifier printed
