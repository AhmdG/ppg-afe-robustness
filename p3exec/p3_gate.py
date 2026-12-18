"""P3-GATE-01 v1.0: builds the UNCHANGED Phase-2 RecordingGate (p2plan/p2_guard.py, 9b97bfbf...) for Phase 3.

Parameter mapping (PI decision 24.11.2026; recorded in Specification v3.0 GATE_MAPPING_3B and in F3B):
    protocol_path    p3_protocol_FROZEN.yaml (must hold `status: FROZEN`; its SHA-256 is the F3B freeze value)
    screening_order  the Phase-3 order, p3_screening_order.txt (SHA-256 402b939c..., checked first)
    reserve_ids      the PROTECTED set = Phase-2 screening-order positions 1-800 (despite the parameter name),
                     from the signed Phase-2 allocation folder (screening_order.txt, SHA-256 e9abad34...)
    pilots           the 5 Phase-2 pilots (pilots.txt, SHA-256 fca2b0ef...)
    stage_ids        the current Phase-3 batch
reserve_ids.txt is not read: the reserve is released and its members are in the Phase-3 order.
Preconditions checked before the gate is built (counts only are reported, never identifiers):
    Phase-3 order: 580 distinct ids of the form p + 6 digits; its sorted list reproduces the pool hash 6f20343e...;
    protected set: 800 distinct + 5 pilots = 805 distinct; Phase-3 order and protected set are disjoint;
    80 Phase-3 ids are Phase-2 order positions 801-880 and the other 500 are not in the Phase-2 order (the reserve).
"""
from __future__ import annotations

import json
import os
import re

VERSION = "p3_gate/1.0"
P3_ORDER_SHA256 = "402b939c263dad61a20f2f5621e223c06ea14e14ad428e2e57bec8a924f1b3cd"
P3_POOL_SORTED_SHA256 = "6f20343e5fd41da7d196e912ef3d4bdc2301beeb0c9a5a1c88ae9d12aa1e1f9d"
P2_ORDER_SHA256 = "e9abad346f1602351b571eb5ddb6375d2c42916a30421580dbaf59266a598bb7"
P2_PILOTS_SHA256 = "fca2b0ef8aeb12f6be13ae5cfdb59aa9a2b99aab8ddb8881309e8b9a03aa9303"
N_POOL, N_PROTECTED_POSITIONS, N_PILOTS, N_P2_ORDER = 580, 800, 5, 880
ID_RE = re.compile(r"^p\d{6}$")


class GateRefused(RuntimeError):
    pass


def _canonical(V, path, want_sha, name):
    """Hash the file, then require the one-id-per-line canonical form (same rule as P2-SCREEN-01 preflight)."""
    h = V.sha_file(path)
    if h != want_sha:
        raise GateRefused(f"{name}: SHA-256 differs from the frozen value")
    ids = V.read_list(path)
    if V.list_sha(ids) != h:
        raise GateRefused(f"{name}: content is not in the canonical one-id-per-line form")
    if not all(ID_RE.match(x) for x in ids):
        raise GateRefused(f"{name}: an identifier does not match ^p\\d{{6}}$")
    return ids


def load_lists(V, order_path, allocation_dir, hashes=None):
    """Returns {"p3", "protected", "pilots", "counts"}. `hashes` overrides the frozen values (synthetic tests only)."""
    H = {"p3": P3_ORDER_SHA256, "pool": P3_POOL_SORTED_SHA256, "p2order": P2_ORDER_SHA256, "pilots": P2_PILOTS_SHA256}
    H.update(hashes or {})
    man_p = os.path.join(allocation_dir, "p2_allocation_manifest.json")
    man = json.load(open(man_p))
    if man.get("mode") != "execute" or man.get("recordings_accessed") != 0:
        raise GateRefused("Phase-2 allocation manifest is not the execute run with 0 recordings accessed")
    if man.get("file_sha256", {}).get("screening_order.txt") != H["p2order"] or man.get("file_sha256", {}).get("pilots.txt") != H["pilots"]:
        raise GateRefused("Phase-2 allocation manifest does not list the frozen list hashes")
    p3 = _canonical(V, order_path, H["p3"], "p3_screening_order.txt")
    p2order = _canonical(V, os.path.join(allocation_dir, "screening_order.txt"), H["p2order"], "Phase-2 screening_order.txt")
    pilots = _canonical(V, os.path.join(allocation_dir, "pilots.txt"), H["pilots"], "Phase-2 pilots.txt")
    if len(p3) != N_POOL or len(set(p3)) != N_POOL:
        raise GateRefused(f"Phase-3 order has {len(p3)} entries ({len(set(p3))} distinct), expected {N_POOL}")
    if V.list_sha(sorted(p3)) != H["pool"]:
        raise GateRefused("sorted Phase-3 order does not reproduce the frozen pool hash")
    if len(p2order) != N_P2_ORDER or len(set(p2order)) != N_P2_ORDER or len(pilots) != N_PILOTS or len(set(pilots)) != N_PILOTS:
        raise GateRefused("Phase-2 list sizes differ from 880 / 5")
    protected = p2order[:N_PROTECTED_POSITIONS]
    prot_all = set(protected) | set(pilots)
    if len(prot_all) != N_PROTECTED_POSITIONS + N_PILOTS:
        raise GateRefused(f"protected set has {len(prot_all)} distinct ids, expected 805")
    if set(p3) & prot_all:
        raise GateRefused(f"{len(set(p3) & prot_all)} Phase-3 ids are in the protected set")
    n_unscreened = len(set(p3) & set(p2order[N_PROTECTED_POSITIONS:]))
    n_other = len(set(p3) - set(p2order))
    if n_unscreened != 80 or n_other != 500:
        raise GateRefused(f"Phase-3 order composition {n_unscreened} unscreened + {n_other} reserve, expected 80 + 500")
    counts = {"p3_order": len(p3), "protected_positions": len(protected), "pilots": len(pilots), "protected_set": len(prot_all),
              "p3_and_protected": 0, "p3_from_phase2_positions_801_880": n_unscreened, "p3_from_reserve": n_other,
              "phase2_allocation_manifest_sha256": V.sha_file(man_p)}
    return {"p3": p3, "protected": protected, "pilots": pilots, "p2order": p2order, "counts": counts}


def build_gate(code, protocol_path, protocol_sha256, lists, stage_ids, recordings_dir):
    """The unchanged RecordingGate with the Phase-3 mapping. stage_ids must be a slice of the Phase-3 order."""
    return code.p2_guard.RecordingGate(protocol_path, protocol_sha256, lists["protected"], lists["pilots"], lists["p3"],
                                       list(stage_ids), recordings_dir)
