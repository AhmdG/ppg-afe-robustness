"""Supply synthetic exclusions during planning tests only."""
import os
import tempfile
from pathlib import Path

def pytest_configure(config):
    config._old_pilots = os.environ.get("PPG_PILOTS_FILE")
    config._fake_dir = tempfile.TemporaryDirectory()
    path = Path(config._fake_dir.name) / "synthetic.txt"
    path.write_text("".join(f"p{n:06d}\n" for n in range(910001, 910006)))
    os.environ["PPG_PILOTS_FILE"] = str(path)

def pytest_unconfigure(config):
    if config._old_pilots is None:
        os.environ.pop("PPG_PILOTS_FILE", None)
    else:
        os.environ["PPG_PILOTS_FILE"] = config._old_pilots
    config._fake_dir.cleanup()
