"""DATA-GATE-03 identity audit on SYNTHETIC HDF5 files (identifier columns only)."""
import json
from pathlib import Path
import h5py, numpy as np, pytest
from pulsedb_afe.tests.test_phase2_feasibility import write_subset
from pulsedb_afe.tools import data_gate03 as G

SCALED = {"info_entries_total": 23, "info_vitaldb": 20, "info_mimic": 3, "train": 8, "calbased": 8, "train_and_calbased": 8, "calfree": 2, "aami_test": 2,
          "aami_cal": 2, "aami_test_and_cal": 2, "previously_used_distinct": 12, "unused_vital": 8}


def write_info(path, names, sources):
    with h5py.File(path, "w") as f:
        g = f.create_group("Dataset_Info"); refs = f.create_group("#refs#")
        for fld, vals in (("Subj_Name", names), ("Source", sources)):
            ds = g.create_dataset(fld, (1, len(vals)), dtype=h5py.ref_dtype)
            for i, v in enumerate(vals):
                ds[0, i] = refs.create_dataset(f"{fld}{i}", data=np.array([ord(c) for c in v], np.uint16).reshape(-1, 1)).ref
        g.create_dataset("Age", data=np.zeros((1, len(names))))                                   # a column the audit must never read


def pid(i, suffix=True):
    return f"p{i:06d}" + ("_1" if suffix else "")


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "pulsedb"; d.mkdir()
    names = [pid(i, False) for i in range(1, 21)] + [pid(i, False) for i in (1, 2, 3)]
    write_info(d / "PulseDB_Info.mat", names, ["VitalDB"] * 20 + ["MIMIC"] * 3)
    for fn, ids in (("VitalDB_Train_Subset.mat", range(1, 9)), ("VitalDB_CalBased_Test_Subset.mat", range(1, 9)), ("VitalDB_CalFree_Test_Subset.mat", (9, 10)),
                    ("VitalDB_AAMI_Test_Subset.mat", (11, 12)), ("VitalDB_AAMI_Cal_Subset.mat", (11, 12))):
        write_subset(d / fn, [pid(i) for i in ids for _ in range(3)])                              # three segments per subject
    (tmp_path / "exp.json").write_text(json.dumps(SCALED))
    return tmp_path, d


def run(tmp, d, out="out", *extra, expected=True):
    args = ["--search-dir", str(d), "--out-dir", str(tmp / out)] + (["--expected-json", str(tmp / "exp.json")] if expected else []) + list(extra)
    return G.main(args), tmp / out


def ev(out):
    return json.loads((out / "data_gate03_evidence.json").read_text())


def test_happy_path_identifies_unused_identifiers_and_reads_only_identifier_columns(data):
    tmp, d = data
    rc, out = run(tmp, d)
    assert rc == 0 and sorted(p.name for p in out.iterdir()) == ["data_gate03_evidence.json", "data_gate03_report.md", "unused_vital_subject_ids.txt"]
    ids = (out / "unused_vital_subject_ids.txt").read_text().split()
    assert ids == [f"p{i:06d}" for i in range(13, 21)]                                              # normalised: suffix removed, sorted
    e = ev(out)
    assert e["valid_for_use"] and e["only_identifier_columns_read"] and e["inputs_unchanged"] and e["n_candidates"] == 8
    assert {x["dataset"] for x in e["provenance"]["datasets_read"]} == {"Dataset_Info/Subj_Name", "Dataset_Info/Source", "Subset/Subject"}
    assert all(c["status"] == "PASS" for c in e["checks"]) and e["info"]["n_ids_in_both_sources"] == 3
    assert e["candidate_overlap_with_used"]["normalised"] == {k: 0 for k in G.SUBSETS} and e["info"]["entries_mimic"] == 3
    assert e["membership"]["used_found_in_inventory_normalised"] == 12 and e["membership"]["used_found_in_inventory_raw_string"] == 0       # normalisation is what makes the match
    import hashlib
    assert e["outputs"]["unused_vital_subject_ids.txt"]["sha256"] == hashlib.sha256((out / "unused_vital_subject_ids.txt").read_bytes()).hexdigest()
    assert e["outputs"]["data_gate03_report.md"]["sha256"] == hashlib.sha256((out / "data_gate03_report.md").read_bytes()).hexdigest()
    rep = (out / "data_gate03_report.md").read_text()
    assert "not eligible subjects" in rep and "No BP labels" in rep and "predefined" in rep
    assert any(o["original"] if isinstance(o, dict) else o for o in e["candidate_original_to_normalised"])


def test_expected_counts_are_not_forced(data):
    tmp, d = data
    rc, out = run(tmp, d, "out_default", expected=False)                                            # real-data expectations on a tiny synthetic set
    e = ev(out)
    assert rc == 2 and not e["valid_for_use"] and e["stop_conditions"]["S1 expected populations cannot be reconciled"]
    assert (out / "unused_vital_subject_ids.UNVERIFIED.txt").exists() and not (out / "unused_vital_subject_ids.txt").exists()
    assert "NOT VALID for use" in (out / "data_gate03_report.md").read_text()
    assert e["n_candidates"] == 8                                                                    # still computed from identities, not forced to 1385


def test_used_subject_missing_from_metadata_is_a_stop(data):
    tmp, d = data
    write_subset(d / "VitalDB_CalFree_Test_Subset.mat", [pid(9), pid(10), pid(99)])
    rc, out = run(tmp, d)
    e = ev(out)
    assert rc == 2 and e["used_missing_from_inventory"]["count"] == 1 and e["used_missing_from_inventory"]["examples"] == ["p000099"]
    assert e["stop_conditions"]["S3 previously used subjects missing from the metadata"] and not e["valid_for_use"]


def test_normalisation_merging_distinct_identifiers_is_a_stop(data):
    tmp, d = data
    names = [pid(i, False) for i in range(1, 21)] + ["p000015_2"] + [pid(i, False) for i in (1, 2, 3)]
    write_info(d / "PulseDB_Info.mat", names, ["VitalDB"] * 21 + ["MIMIC"] * 3)
    rc, out = run(tmp, d); e = ev(out)
    assert rc == 2 and e["collisions"]["n_inventory"] == 1 and e["stop_conditions"]["S4 normalisation produces ambiguous identities"]


def test_overlap_between_main_populations_is_a_stop(data):
    tmp, d = data
    write_subset(d / "VitalDB_CalFree_Test_Subset.mat", [pid(9), pid(10), pid(11)])                 # CalFree person also in AAMI
    rc, out = run(tmp, d); e = ev(out)
    assert rc == 2 and any(c["name"].endswith("CalFree∩AAMI") and c["status"] == "FAIL" for c in e["checks"])


def test_non_hdf5_input_is_refused_without_a_scipy_fallback(data):
    tmp, d = data
    (d / "VitalDB_AAMI_Cal_Subset.mat").write_bytes(b"MATLAB 5.0 MAT-file, not HDF5" + b"\0" * 200)
    rc, out = run(tmp, d)
    assert rc == 2 and "not an HDF5" in ev(out)["stop"]


def test_unrecognised_source_labels_stop_until_mapped_explicitly(data):
    tmp, d = data
    names = [pid(i, False) for i in range(1, 21)] + [pid(i, False) for i in (1, 2, 3)]
    write_info(d / "PulseDB_Info.mat", names, ["A"] * 20 + ["B"] * 3)
    rc, out = run(tmp, d); e = ev(out)
    assert rc == 2 and e["stop_conditions"]["S2 identifier formats / source labels cannot be interpreted reliably"]
    rc, out = run(tmp, d, "out2", "--vital-source-values", "A")
    assert rc == 0 and ev(out)["n_candidates"] == 8


def test_identifiers_outside_the_known_patterns_are_a_stop(data):
    tmp, d = data
    write_subset(d / "VitalDB_AAMI_Test_Subset.mat", [pid(11), pid(12), "weird-id"])
    rc, out = run(tmp, d); e = ev(out)
    assert rc == 2 and any("outside" in str(x) for x in e["stop_conditions"]["S2 identifier formats / source labels cannot be interpreted reliably"])


def test_missing_ambiguous_files_and_reused_output_dir_are_input_errors(data, tmp_path_factory):
    tmp, d = data
    assert G.main(["--search-dir", str(tmp_path_factory.mktemp("empty")), "--out-dir", str(tmp / "o")]) == 3
    other = tmp_path_factory.mktemp("copy"); import shutil
    shutil.copy(d / "PulseDB_Info.mat", other); (other / "PulseDB_Info.mat").write_bytes((other / "PulseDB_Info.mat").read_bytes() + b"x")
    assert G.main(["--search-dir", str(d), "--search-dir", str(other), "--out-dir", str(tmp / "o2")]) == 3
    rc, out = run(tmp, d, "o3"); assert rc == 0
    assert run(tmp, d, "o3")[0] == 3                                                                 # never reuses a folder
    assert G.main(["--search-dir", str(d), "--file", f"info={d / 'PulseDB_Info.mat'}", "--out-dir", str(tmp / "o4"), "--expected-json", str(tmp / "exp.json")]) == 0


def test_case_insensitive_names_and_refusal_to_read_other_columns(data, tmp_path):
    tmp, d = data
    (d / "VitalDB_CalFree_Test_Subset.mat").rename(d / "VitalDB_Calfree_Test_Subset.mat")        # the spelling used in the project folder
    assert run(tmp, d)[0] == 0
    with h5py.File(d / "PulseDB_Info.mat", "r") as f, pytest.raises(G.StopInput, match="not an identifier column"):
        G.read_text_column(f, "Dataset_Info", "Age", [])


def replace_calbased_subset_with_info(d, sources=None, truncate_sources=False):
    """Synthetic CalBased Info layout. Do not include any real BP/PPG data."""
    path = d / "VitalDB_CalBased_Test_Info.mat"
    (d / "VitalDB_CalBased_Test_Subset.mat").unlink()
    names = [pid(i) for i in range(1, 9) for _ in range(3)]
    sources = (["VitalDB"] * len(names)) if sources is None else sources
    if truncate_sources:
        sources = sources[:-1]
    with h5py.File(path, "w") as f:
        g = f.create_group("VitalDB_CalBased_Test_Subset")
        refs = f.create_group("#refs#")
        for fld, vals in (("Subj_Name", names), ("Source", sources)):
            ds = g.create_dataset(fld, (1, len(vals)), dtype=h5py.ref_dtype)
            for i, val in enumerate(vals):
                ds[0, i] = refs.create_dataset(
                    f"{fld}{i}", data=np.array([ord(c) for c in val], np.uint16).reshape(-1, 1)
                ).ref
        g.create_dataset("Seg_SBP", data=np.zeros((1, len(names))))  # must never be read
    return path


def test_calbased_info_alternative_matches_train_without_reading_bp(data):
    tmp, d = data
    info_path = replace_calbased_subset_with_info(d)
    rc, out = run(tmp, d, "calbased_info", "--file", f"calbased={info_path}")
    assert rc == 0
    e = ev(out)
    assert e["valid_for_use"] and e["n_candidates"] == 8
    assert e["provenance"]["inputs"]["calbased"]["path"] == str(info_path)
    ds_read = {entry["dataset"] for entry in e["provenance"]["datasets_read"]}
    assert "VitalDB_CalBased_Test_Subset/Subj_Name" in ds_read
    assert "VitalDB_CalBased_Test_Subset/Source" in ds_read
    assert "VitalDB_CalBased_Test_Subset/Seg_SBP" not in ds_read
    assert all(c["status"] == "PASS" for c in e["checks"])


def test_calbased_info_rejects_wrong_sources(data):
    tmp, d = data
    src = ["VitalDB"] * 24
    src[0] = "MIMIC"
    info_path = replace_calbased_subset_with_info(d, src)
    rc, out = run(tmp, d, "invalid_source", "--file", f"calbased={info_path}")
    assert rc == 2 and "only VitalDB" in ev(out)["stop"]
    assert not (out / "unused_vital_subject_ids.txt").exists()


def test_calbased_info_rejects_name_source_mismatch(data):
    tmp, d = data
    info_path = replace_calbased_subset_with_info(d, truncate_sources=True)
    rc, out = run(tmp, d, "mismatch", "--file", f"calbased={info_path}")
    assert rc == 2 and "length mismatch" in ev(out)["stop"]
    assert not (out / "unused_vital_subject_ids.txt").exists()
