"""Frozen-model identity gate (Specification v2.0 FrozenModelSpec.sha256_*). Torch-free."""
from __future__ import annotations


class ModelIdentityError(RuntimeError):
    pass


def expected_hashes(cfg: dict) -> dict:
    """{'SBP': sha, 'DBP': sha} from reference.yaml `model_record`; {} when absent."""
    rec = (cfg or {}).get("model_record") or {}
    out = {t: rec.get(f"sha256_{t.lower()}") for t in ("SBP", "DBP")}
    return {t: str(v).lower() for t, v in out.items() if v}


def verify_hashes(fingerprints: dict, expected: dict, enforce: bool = True) -> dict:
    """Compare measured checkpoint SHA256 values with the expected ones.
    Returns {'SBP': {'expected','measured','ok'}, ...}; raises ModelIdentityError on mismatch when enforce."""
    res = {}
    for t, exp in expected.items():
        got = str(fingerprints.get(t, "")).lower()
        res[t] = {"expected": exp, "measured": got, "ok": got == exp}
    bad = [t for t, r in res.items() if not r["ok"]]
    if bad and enforce:
        raise ModelIdentityError(
            "checkpoint SHA256 differs from Specification v2.0 for " + ", ".join(bad) + ": "
            + "; ".join(f"{t}: expected {res[t]['expected'][:12]}..., got {res[t]['measured'][:12]}..." for t in bad)
            + ". Re-run with --allow-hash-mismatch only for a deliberate, documented deviation.")
    return res
