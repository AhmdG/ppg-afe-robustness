import json
import pytest
from scripts import reproduce as r
from p2plan import p2_allocate
from p3plan import p3_make_order


def test_allocation_paths(tmp_path, monkeypatch):
    # Synthetic cohort. Replace the expected digests only in this test.
    ids = [f"p{i:06d}" for i in range(1385)]
    pilots = tmp_path / "five.txt"
    pilots.write_text("\n".join(ids[:5])+"\n")
    pool = tmp_path / "pool.txt"
    pool.write_text("\n".join(reversed(ids[5:]))+"\n")
    ref = p2_allocate.allocate(ids, pilots=ids[:5])
    order = p3_make_order.make_order(ref["reserve"],ref["screening"],ids[:5])["order"]
    with pytest.raises(ValueError,match="allocation differs"):
        r.orders(tmp_path,pool=pool)
    for k, key in [("screening","screening_order.txt"),("reserve","reserve_ids.txt")]:
        monkeypatch.setitem(r.order.EXPECTED,key,r.order.list_sha256(ref[k]))
    monkeypatch.setitem(r.order.EXPECTED,"pilots.txt",r.digest(pilots))
    monkeypatch.setattr(r,"ORDER_3B",r.order.list_sha256(order))
    assert r.orders(tmp_path,pool=pool) == (ref["screening"],order)
    for sid in ids:
        (tmp_path/(sid+".mat")).touch()
    assert r.orders(tmp_path,pilots=pilots) == (ref["screening"],order)


def test_redraw_rejects_bad_counts(tmp_path):
    (tmp_path/"flow.json").write_text(json.dumps([{},{}]))
    with pytest.raises(ValueError,match="Invalid screening"):
        r.redraw(tmp_path,tmp_path,tmp_path/"bad")


@pytest.mark.parametrize("stage,expected", [("p2",37),("3b",13),("3a",51),("3ar",51)])
def test_design(stage,expected):
    _, code = r.screening_code()
    ex = r.design(stage,code)
    conditions = ex.c1 + ex.c2[1:] if stage=="3b" else ex.conditions
    assert len(conditions)==expected
    if stage=="3b":
        assert ex.study1["afe"]["random_seed_base"]==20261201
    if stage in ("3a","3ar"):
        assert ex.rows_per_subject == 7436
