import json, zlib
from pathlib import Path
import pytest, yaml
from pulsedb_afe import __version__
from pulsedb_afe.models.identity import ModelIdentityError, expected_hashes, verify_hashes
from pulsedb_afe.provenance import (build_manifest, code_hash, diff_settings, effective_settings, subject_seed_id)

CFGDIR = Path(__file__).resolve().parents[1] / "config"
STUDY = yaml.safe_load(open(CFGDIR / "study.yaml"))
REF = yaml.safe_load(open(CFGDIR / "reference.yaml"))


def _names_by_crc():
    lo = hi = None
    for i in range(10000):
        n = f"p{i:06d}"
        c = zlib.crc32(n.encode())
        if c < 2**31 and lo is None: lo = n
        if c >= 2**31 and hi is None: hi = n
        if lo and hi: return lo, hi


def test_seed_modes_agree_below_2_31_and_differ_above():
    lo, hi = _names_by_crc()
    assert subject_seed_id(lo, "legacy_masked") == subject_seed_id(lo, "spec_literal") == zlib.crc32(lo.encode())
    assert subject_seed_id(hi, "legacy_masked") == zlib.crc32(hi.encode()) & 0x7FFFFFFF
    assert subject_seed_id(hi, "spec_literal") == zlib.crc32(hi.encode()) != subject_seed_id(hi, "legacy_masked")
    with pytest.raises(ValueError):
        subject_seed_id(lo, "nope")


def test_default_study_keeps_legacy_seed_and_no_floor():
    e = effective_settings(STUDY)
    assert e["afe"]["seed_mode"] == "legacy_masked" and e["eligibility"]["min_eligible_segments_per_subject"] == 0


def test_old_study_without_new_keys_equals_new_defaults():
    old = json.loads(json.dumps(STUDY))
    old["afe"].pop("seed_mode"); old.pop("eligibility")
    assert diff_settings(old, STUDY) == {}                 # historical run_meta studies stay comparable
    new = json.loads(json.dumps(STUDY)); new["afe"]["seed_mode"] = "spec_literal"
    assert list(diff_settings(old, new)) == ["afe.seed_mode"]


def test_doc_only_keys_do_not_count_as_differences():
    a = json.loads(json.dumps(STUDY)); a["grids"]["fs_hz_extension"] = [1.0]
    a["interpretation"] = {"x": 1}
    assert diff_settings(a, STUDY) == {}


def test_code_hash_is_stable_hex():
    h = code_hash(); assert h == code_hash() and len(h) == 64


def test_hash_gate():
    exp = expected_hashes(REF)
    assert set(exp) == {"SBP", "DBP"} and all(len(v) == 64 for v in exp.values())
    ok = verify_hashes(dict(exp), exp)
    assert all(r["ok"] for r in ok.values())
    bad = dict(exp); bad["DBP"] = "0" * 64
    with pytest.raises(ModelIdentityError, match="DBP"):
        verify_hashes(bad, exp)
    assert not verify_hashes(bad, exp, enforce=False)["DBP"]["ok"]       # explicit override records the mismatch
    assert expected_hashes({}) == {} and verify_hashes({"SBP": "x"}, {}) == {}


def test_manifest_contents(tmp_path):
    m = build_manifest(argv=["--a"], study_path=CFGDIR / "study.yaml", study=STUDY, config_path=CFGDIR / "reference.yaml",
                       cfg=REF, data_root=tmp_path, fingerprints=expected_hashes(REF), expected_hashes=expected_hashes(REF),
                       subjects_selected=["a", "b"])
    assert m["package_version"] == __version__ and m["checkpoints_match_spec"] is True
    assert m["seed_mode"] == "legacy_masked" and m["n_subjects_selected"] == 2
    assert yaml.safe_load(m["study_yaml"])["grids"] == STUDY["grids"]
    json.dumps(m)
    m2 = build_manifest(argv=None, study_path=CFGDIR / "study.yaml", study=STUDY, config_path=CFGDIR / "reference.yaml", cfg=REF,
                        data_root=tmp_path, fingerprints={"SBP": "x", "DBP": "y"}, expected_hashes=expected_hashes(REF), subjects_selected=[])
    assert m2["checkpoints_match_spec"] is False
