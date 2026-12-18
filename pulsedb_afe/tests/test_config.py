from pathlib import Path
import numbers
import yaml

CFG = Path(__file__).resolve().parents[1] / "config" / "reference.yaml"


def _walk(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_numeric_fields_are_numbers_not_strings():
    """PyYAML parses '1e-12' as a string; every threshold must be a real number."""
    cfg = yaml.safe_load(open(CFG))
    for key, v in _walk(cfg):
        if any(s in key for s in ("threshold", "tol", "mmHg", "fs", "seed", "batch")):
            assert isinstance(v, numbers.Number), (key, v)


def test_frozen_constants():
    c = yaml.safe_load(open(CFG))
    assert c["preprocessing"]["fs"] == 125.0 and c["preprocessing"]["segment_length"] == 1250
    assert c["preprocessing"]["filter"]["band_hz"] == [0.5, 8.0]
    assert c["context"]["segments_per_side"] == 4 and c["dataset"]["n_eligible_segments"] == 43733


def test_runner_reads_every_section():
    src = (CFG.parents[1] / "experiments" / "reference_validation.py").read_text()
    for needle in ("rt[\"seed\"]", "rt[\"batch_size\"]", "rt[\"device\"]", "wave_rmse_threshold", "stored_bridge_tol",
                   "timestamp_tol_factor", "require_nl_ge", "checkA_sbp_max_delta_mmHg", "recon_mae_tolerance_mmHg"):
        assert needle in src, needle
