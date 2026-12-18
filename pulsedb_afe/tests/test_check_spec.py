import copy, json
from pathlib import Path
import yaml
from pulsedb_afe.tools import check_spec_vs_config as C

CFG = Path(__file__).resolve().parents[1] / "config"


def run(tmp_path, study=None, ref=None, *extra):
    args = ["--json", str(tmp_path / "o.json")]
    if study is not None:
        p = tmp_path / "s.yaml"; p.write_text(yaml.safe_dump(study)); args += ["--study", str(p)]
    if ref is not None:
        p = tmp_path / "r.yaml"; p.write_text(yaml.safe_dump(ref)); args += ["--config", str(p)]
    rc = C.main(args + list(extra))
    return rc, {r["check"]: r for r in json.loads((tmp_path / "o.json").read_text())["checks"]}


def test_shipped_configs_pass_with_documented_deviation_and_lineage_recorded(tmp_path):
    rc, r = run(tmp_path)
    assert rc == 0 and not [k for k, v in r.items() if v["status"] == "FAIL"]
    assert r["afe.seed_mode"]["status"] == "DEVIATION" and r["lineage.relation_to_calfree_test_subset (G0 item 3)"]["status"] == "INFO"
    assert C.main(["--strict", "--json", str(tmp_path / "o2.json")]) == 1          # strict: deviation/open are failures


def test_spec_literal_study_clears_the_deviation(tmp_path):
    s = yaml.safe_load(open(CFG / "study.yaml")); s["afe"]["seed_mode"] = "spec_literal"
    rc, r = run(tmp_path, s)
    assert rc == 0 and r["afe.seed_mode"]["status"] == "PASS"


def test_tampered_grid_or_setting_fails(tmp_path):
    s = yaml.safe_load(open(CFG / "study.yaml")); s["grids"]["snr_db"] = [40.0, 30.0, 20.0]
    rc, r = run(tmp_path, s); assert rc == 1 and r["grids.snr_db"]["status"] == "FAIL"
    s = yaml.safe_load(open(CFG / "study.yaml")); s["afe"]["noise_repetitions"] = 3; s["afe"]["filter_order"] = 2
    rc, r = run(tmp_path, s); assert rc == 1 and r["afe.noise_repetitions"]["status"] == "FAIL" and r["afe.filter_order"]["status"] == "FAIL"
    s = yaml.safe_load(open(CFG / "study.yaml")); s["eligibility"] = {"min_eligible_segments_per_subject": 10}   # S6 smuggled into the MAIN study
    rc, r = run(tmp_path, s); assert rc == 1 and r["eligibility.min_eligible_segments_per_subject"]["status"] == "FAIL"


def test_wrong_model_hash_or_constants_in_reference_fail(tmp_path):
    ref = yaml.safe_load(open(CFG / "reference.yaml")); ref["model_record"]["sha256_sbp"] = "0" * 64
    rc, r = run(tmp_path, None, ref); assert rc == 1 and r["model_record.sha256_sbp"]["status"] == "FAIL"
    ref = yaml.safe_load(open(CFG / "reference.yaml")); ref["preprocessing"]["filter"]["band_hz"] = [0.5, 10.0]; ref["identity_regression"]["sbp_baseline_mae_mmHg"] = 12.0
    rc, r = run(tmp_path, None, ref)
    assert rc == 1 and r["preprocessing.filter.band_hz"]["status"] == "FAIL" and r["identity_regression.sbp_baseline_mae"]["status"] == "FAIL"


def test_every_shipped_config_is_clean(tmp_path):
    for p in [CFG / "study_v2_e2b_sampling.yaml", *sorted((CFG / "sensitivity").glob("*.yaml"))]:
        rc = C.main(["--study", str(p), "--json", str(tmp_path / "x.json")])
        assert rc == 0, p.name


def test_sensitivity_with_extra_change_is_flagged(tmp_path):
    from pulsedb_afe.experiments.sensitivity import build_sensitivity_study
    s = build_sensitivity_study(yaml.safe_load(open(CFG / "study.yaml")), "S3"); s["afe"]["noise_repetitions"] = 4
    rc, r = run(tmp_path, s); assert rc == 1 and r["afe.noise_repetitions"]["status"] == "FAIL"


def test_altered_spec_file_fails_sha(tmp_path):
    p = tmp_path / "spec.py"; p.write_text(C.EMBEDDED_SPEC.read_text() + "\n# edited\n")
    rc = C.main(["--spec", str(p), "--json", str(tmp_path / "o.json")])
    assert rc == 1 and C.sha256_file(C.EMBEDDED_SPEC) == C.SPEC_V2_0_SHA256


def test_seed_impact_report(tmp_path):
    import pandas as pd
    d = tmp_path / "run"; d.mkdir()
    pd.DataFrame({"subject": [f"p{i:06d}" for i in range(200)]}).to_csv(d / "per_subject_metrics.csv", index=False)
    rc, r = run(tmp_path, None, None, "--subjects-from", str(d))
    key = "seed impact: subjects whose noise stream differs legacy vs spec_literal"
    n = int(r[key]["actual"].split()[0]); assert 60 < n < 140                         # ~half of the names have crc32 >= 2**31


def test_audit_run_on_synthetic_and_on_tampered(tmp_path):
    import numpy as np, pandas as pd
    from pulsedb_afe.tools import audit_run as A
    from pulsedb_afe.experiments.design import build_conditions
    from pulsedb_afe.experiments.sweep import COLS
    study = yaml.safe_load(open(CFG / "study.yaml")); spec_hash = {"SBP": "2b047a8527f393cd2d694fe5dc8d7e7605f1cfc5e04a791b8fdddd4ba90ae37b",
                                                                  "DBP": "088b68e3fa0ed0cdd8f0ccaa0df4c09cc5881f6c9e34b5c6ab007bec28cbe520"}
    rows = []
    for s in range(3):
        for c in build_conditions(study, ("snr_db", "bits")):
            for rep_i in range(c.n_reps):
                for role, i in [("cal", 0), ("cal_rep", 1), ("query", 2), ("query", 3)]:
                    rows.append((c.cid, c.param, np.nan if c.level is None else c.level, rep_i, f"s{s}", i, role, float(i), 1., 1., 1., 1.))
    d = tmp_path / "run"; d.mkdir()
    pd.DataFrame(rows, columns=COLS).to_csv(d / "predictions.csv", index=False)
    (d / "run_meta.json").write_text(json.dumps({"study": study, "fingerprints": spec_hash}))
    rep = A.audit(d, expect_subjects=3)
    assert rep.n["FAIL"] == 0, [r for r in rep.rows if r["status"] == "FAIL"]
    assert A.main(["--run-dir", str(d), "--expect-subjects", "144"]) == 1          # wrong subject count
    (d / "run_meta.json").write_text(json.dumps({"study": study, "fingerprints": {**spec_hash, "DBP": "0" * 64}}))
    assert any(r["status"] == "FAIL" and "DBP" in r["check"] for r in A.audit(d, 3).rows)
