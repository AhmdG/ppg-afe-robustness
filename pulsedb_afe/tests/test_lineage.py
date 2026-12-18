import json
import h5py, numpy as np, pandas as pd, pytest
from pulsedb_afe.tools import check_subject_overlap as L


def _h5(path, subjects, as_refs=True, group="Subset", field="Subject"):
    with h5py.File(path, "w") as f:
        g = f.create_group(group)
        if as_refs:
            refs = f.create_group("#refs#"); dt = h5py.ref_dtype
            ds = g.create_dataset(field, (len(subjects), 1), dtype=dt)
            for i, s in enumerate(subjects):
                r = refs.create_dataset(f"c{i}", data=np.array([ord(c) for c in s], dtype=np.uint16).reshape(-1, 1))
                ds[i, 0] = r.ref
        else:
            g.create_dataset(field, data=np.array([[ord(c) for c in s.ljust(8)] for s in subjects], dtype=np.uint16).T)


TRAIN = [f"p{i:06d}" for i in range(1, 30)] * 3        # 29 persons, 87 segments
EVAL = [f"p{i:06d}" for i in range(100, 106)]


def test_read_cell_array_of_chars(tmp_path):
    _h5(tmp_path / "t.mat", TRAIN)
    got = L.read_subject_field(tmp_path / "t.mat")
    assert got == TRAIN and len(got) == 87


def test_read_char_matrix(tmp_path):
    _h5(tmp_path / "c.mat", ["p000001", "p000002"], as_refs=False)
    assert L.read_subject_field(tmp_path / "c.mat") == ["p000001", "p000002"]


def test_missing_field_has_helpful_error(tmp_path):
    _h5(tmp_path / "x.mat", TRAIN, field="Other")
    with pytest.raises(KeyError, match="Subset/Subject"):
        L.read_subject_field(tmp_path / "x.mat")


def test_no_overlap_one_to_one():
    r = L.lineage(TRAIN, EVAL, [f"{n}.mat" for n in EVAL], {f"{n}.mat": [n] for n in EVAL})
    assert r["training_segments"] == 87 and r["training_persons"] == 29 and r["evaluation_persons"] == 6
    assert r["overlap_persons"] == 0 and r["G0_item1_pass"] and r["G0_item2_pass"] and r["one_file_is_one_person"]
    assert r["relation_to_CalFree_test_subset"] is None


def test_overlap_is_detected_also_through_record_suffix():
    ev = EVAL + ["p000005_1"]                             # same person as training p000005, hidden by a suffix
    r = L.lineage(TRAIN, ev, [f"{n}.mat" for n in ev], {f"{n}.mat": [n] for n in ev})
    assert r["overlap_persons"] == 1 and r["overlap_ids"] == ["p000005"] and not r["G0_item1_pass"]


def test_suffix_hides_two_records_of_one_person():
    ev = EVAL + ["p000100_1"]
    r = L.lineage(TRAIN, ev, [f"{n}.mat" for n in ev], {f"{n}.mat": [n] for n in ev})
    assert not r["one_file_is_one_person"] and r["persons_with_several_names"] == {"p000100": ["p000100", "p000100_1"]}
    assert r["G0_item1_pass"] and not r["G0_item2_pass"]


def test_one_file_with_two_persons_and_person_in_two_files():
    r = L.lineage(TRAIN, EVAL[:2], ["a.mat"], {"a.mat": EVAL[:2]})
    assert r["files_with_several_persons"] == {"a.mat": EVAL[:2]} and not r["G0_item2_pass"]
    r = L.lineage(TRAIN, EVAL[:1], ["a.mat", "b.mat"], {"a.mat": EVAL[:1], "b.mat": EVAL[:1]})
    assert r["persons_in_several_files"] == {EVAL[0]: ["a.mat", "b.mat"]} and not r["G0_item2_pass"]


@pytest.mark.parametrize("calfree,rel", [
    (EVAL, "all"), (EVAL + ["p000200", "p000201"], "subset"), (EVAL[:3], "other"), (["p000300"], "other"), (EVAL[:3] + ["p000300"], "other")])
def test_relation_to_calfree(calfree, rel):
    r = L.lineage(TRAIN, EVAL, [f"{n}.mat" for n in EVAL], {f"{n}.mat": [n] for n in EVAL}, calfree)
    assert r["relation_to_CalFree_test_subset"] == rel and r["calfree_persons"] == len(set(calfree))


def test_calfree_overlap_with_training_is_reported():
    r = L.lineage(TRAIN, EVAL, [f"{n}.mat" for n in EVAL], None, EVAL + ["p000001"])
    assert r["calfree_overlap_with_training_persons"] == 1


def test_cli_with_id_lists(tmp_path, capsys):
    (tmp_path / "train.txt").write_text("\n".join(TRAIN)); (tmp_path / "eval.txt").write_text("\n".join(EVAL))
    (tmp_path / "cf.txt").write_text("\n".join(EVAL + ["p000999"]))
    out = tmp_path / "res.json"
    rc = L.main(["--train-ids", str(tmp_path / "train.txt"), "--eval-ids", str(tmp_path / "eval.txt"),
                 "--calfree-ids", str(tmp_path / "cf.txt"), "--out", str(out)])
    assert rc == 0 and json.loads(out.read_text())["relation_to_CalFree_test_subset"] == "subset"
    (tmp_path / "eval2.txt").write_text("\n".join(EVAL + ["p000003"]))
    assert L.main(["--train-ids", str(tmp_path / "train.txt"), "--eval-ids", str(tmp_path / "eval2.txt")]) == 2
    assert L.main(["--train-mat", str(tmp_path / "missing.mat"), "--eval-ids", str(tmp_path / "eval.txt")]) == 3


def test_cli_from_manifest(tmp_path):
    root = tmp_path / "d"; (root / "m").mkdir(parents=True)
    import yaml, copy
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(L.__file__).resolve().parents[1] / "config" / "reference.yaml"))
    man = [dict(subset_row_0based=i, has_both_context=1, subject_filename=f"{n}.mat", Subj_Name=n, segment_index_python_0based=1) for i, n in enumerate(EVAL)]
    ver = [dict(subset_row_0based=i, **{"pass": 1}, raw_filter_normalize_rmse=0.0) for i in range(len(EVAL))]
    cfg["dataset"]["manifest_csv"], cfg["dataset"]["verification_csv"] = "m/man.csv", "m/ver.csv"
    pd.DataFrame(man).to_csv(root / "m/man.csv", index=False); pd.DataFrame(ver).to_csv(root / "m/ver.csv", index=False)
    cp = tmp_path / "ref.yaml"; cp.write_text(yaml.safe_dump(cfg))
    (tmp_path / "train.txt").write_text("\n".join(TRAIN))
    assert L.main(["--config", str(cp), "--data-dir", str(root), "--train-ids", str(tmp_path / "train.txt"), "--out", str(tmp_path / "o.json")]) == 0
    assert json.loads((tmp_path / "o.json").read_text())["evaluation_files"] == 6
