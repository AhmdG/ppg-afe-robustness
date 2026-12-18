"""Run provenance, effective-settings normalisation and seed convention (torch-free).

* ``effective_settings`` fills the defaults the runner applies when a key is absent, so a historical
  ``run_meta.json`` (written before v0.4.0, without the newer keys) can be compared with a new study file.
* ``subject_seed_id`` implements the two noise-seed conventions (see CHANGES v0.4.0).
* ``build_manifest`` records everything needed to reproduce / audit a run.
"""
from __future__ import annotations
import copy, datetime as _dt, hashlib, json, platform, sys, zlib
from pathlib import Path

import yaml

from . import __version__

SEED_MODES = ("legacy_masked", "spec_literal")
ANALYSIS_VERSION = "0.4.0"
PKG_DIR = Path(__file__).resolve().parent

# Defaults the runner applies when a key is missing from a study file.
DEFAULTS = {
    "afe": {"seed_mode": "legacy_masked", "filter_order": 1, "noise_repetitions": 5,
            "noise_reference": "subject", "ref_peak_pct": 99.9, "ref_range_pct": [0.05, 99.95]},
    "calibration": {"query_selection": "even", "representative_calibration": True,
                    "min_query_segments": 1, "max_query_segments_per_subject": 50},
    "eligibility": {"min_eligible_segments_per_subject": 0},
}
EXECUTABLE_SECTIONS = ("grids", "afe", "calibration", "eligibility", "metrics")
# keys that are documentation only and never influence a run
DOC_ONLY_GRID_KEYS = ("fs_hz_extension",)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def code_hash(pkg_dir: Path = PKG_DIR) -> str:
    """Hash of every .py / .yaml file in the package (relative path + bytes), order independent of the OS."""
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*")):
        if p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(pkg_dir)).replace("\\", "/").encode())
            h.update(b"\0"); h.update(p.read_bytes()); h.update(b"\0")
    return h.hexdigest()


def effective_settings(study: dict) -> dict:
    """Executable settings only (documentation sections dropped), defaults filled in."""
    out = {}
    for sec in EXECUTABLE_SECTIONS:
        d = copy.deepcopy(study.get(sec, {}) or {})
        for k, v in DEFAULTS.get(sec, {}).items():
            d.setdefault(k, copy.deepcopy(v))
        if sec == "grids":
            for k in DOC_ONLY_GRID_KEYS:
                d.pop(k, None)
        out[sec] = d
    return out


def diff_settings(a: dict, b: dict) -> dict:
    """{'section.key': (value_a, value_b)} for every executable setting that differs."""
    ea, eb = effective_settings(a), effective_settings(b)
    diff = {}
    for sec in EXECUTABLE_SECTIONS:
        for k in sorted(set(ea[sec]) | set(eb[sec])):
            if ea[sec].get(k, "<absent>") != eb[sec].get(k, "<absent>"):
                diff[f"{sec}.{k}"] = (ea[sec].get(k, "<absent>"), eb[sec].get(k, "<absent>"))
    return diff


def subject_seed_id(name: str, mode: str = "legacy_masked") -> int:
    """Subject component of the noise SeedSequence.

    legacy_masked : crc32(name) & 0x7FFFFFFF   (what v0.3.x and every existing run used)
    spec_literal  : crc32(name)                (Specification v2.0 text: SeedSequence([base+rep, crc32(subject), seg]))
    The two coincide whenever crc32(name) < 2**31 (about half of all names)."""
    if mode not in SEED_MODES:
        raise ValueError(f"seed_mode must be one of {SEED_MODES}, got {mode!r}")
    c = zlib.crc32(str(name).encode())
    return c & 0x7FFFFFFF if mode == "legacy_masked" else c


def build_manifest(*, argv, study_path, study: dict, config_path, cfg: dict, data_root, fingerprints: dict,
                   expected_hashes: dict | None, subjects_selected: list, extra: dict | None = None) -> dict:
    study_txt = Path(study_path).read_text()
    cfg_txt = Path(config_path).read_text()
    m = {
        "manifest_version": 1,
        "package_version": __version__,
        "analysis_version": ANALYSIS_VERSION,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "python": sys.version.split()[0], "platform": platform.platform(),
        "code_sha256": code_hash(),
        "study_file": str(study_path), "study_file_sha256": sha256_text(study_txt),
        "study_yaml": study_txt, "effective_settings": effective_settings(study),
        "reference_file": str(config_path), "reference_file_sha256": sha256_text(cfg_txt),
        "data_root": str(Path(data_root).resolve()),
        "checkpoint_sha256": fingerprints, "expected_checkpoint_sha256": expected_hashes,
        "checkpoints_match_spec": (None if not expected_hashes else
                                   all(fingerprints.get(t) == expected_hashes.get(t) for t in expected_hashes)),
        "seed_mode": effective_settings(study)["afe"]["seed_mode"],
        "n_subjects_selected": len(subjects_selected), "subjects_selected": list(subjects_selected),
    }
    if extra:
        m.update(extra)
    return m


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
