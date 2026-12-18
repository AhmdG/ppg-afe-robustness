"""Regression guard on real PulseDB assets. Skipped unless $PULSEDB_DIR points at the data root
(containing PulseDB_Vital_selected/, PulseDB_v2_context_audit/, pulsedb_outputs/)."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

PULSEDB_DIR = Path(os.environ["PULSEDB_DIR"]) if os.environ.get("PULSEDB_DIR") else None
HAS_DATA = PULSEDB_DIR is not None and (PULSEDB_DIR / "PulseDB_Vital_selected").is_dir()
pytest.importorskip("torch")


def _run(tmp_path, *extra):
    out = tmp_path / "ref"
    cp = subprocess.run([sys.executable, "-m", "pulsedb_afe.experiments.reference_validation",
                         "--data-dir", str(PULSEDB_DIR), "--out-dir", str(out), *extra])
    return cp.returncode, json.loads((out / "summary.json").read_text())


@pytest.mark.skipif(not HAS_DATA, reason="PulseDB assets not available")
def test_smoke_three_subjects(tmp_path):
    rc, s = _run(tmp_path, "--max-subjects", "3")
    assert rc == 0, s["checks"]
    assert all(s["checks"].values()), s["checks"]
    # a subset can never exceed the full-set historical maxima
    assert s["SBP"]["checkB_max_abs_mmHg"] <= 0.0195 and s["DBP"]["checkB_max_abs_mmHg"] <= 0.0173
    assert s["skipped"] == {}


@pytest.mark.slow
@pytest.mark.skipif(not HAS_DATA, reason="PulseDB assets not available")
def test_full_reference_reproduces_baseline(tmp_path):
    rc, s = _run(tmp_path)
    assert rc == 0, {k: v for k, v in s["checks"].items() if not v}
    assert s["n_segments"] == 43733 and s["n_subjects"] == 144
