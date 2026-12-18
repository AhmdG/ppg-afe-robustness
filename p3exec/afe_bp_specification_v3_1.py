#!/usr/bin/env python3
"""Specification v3.1: Phase-3 Stage 3A-R, the re-centred combination arm (exploratory).

Written beside v3.0, which is NOT edited: v3.1 adds one arm and changes nothing in v3.0, Stage 3A or Stage 3B.
Reason: the signed Stage-3A results record (d7b02e73..., s.5) found that in every combination containing the analog
high-pass together with quantisation or clipping, the high-pass removes the signal's level, the filtered signal lies
outside the fixed quantiser window and clip limits (defined on the clean signal with its level, v2.0), and 35-47 % of
windows fail. Stage 3A-R repeats the full Stage-3A grid with ONE change (PI decision 01.12.2026: option (a), full grid):

    RECENTRE: in every combination that contains the analog high-pass, the subject's clean mean level (reference
    mean_level, the level about which the v2.0 clip limits are defined) is added to the signal immediately after the
    high-pass, before noise, sampling, quantisation and clipping. This models AC coupling followed by a bias network
    that restores the operating point. Singles and clean are unchanged (the package's own make_afe and VirtualAFE).

Everything else is Stage 3A as frozen by F3A (814bbda1...): conditions (Specification v3.0 STAGE_3A rule, 51 conditions,
143 realisations), effective study (Phase 2), seeds (20261014 + realisation; no new seed), first-order filters, gate,
cohort (458 signed Phase-2 subjects), metrics, bootstrap (B = 2,000, seed 20261014), read-out modes and labels.

    python afe_bp_specification_v3_1.py check --v30 <path to afe_bp_specification_v3_0.py>
"""
from __future__ import annotations

import hashlib
import sys

SPEC_VERSION = "3.1"
BASE = {"file": "afe_bp_specification_v3_0.py",
        "sha256": "30b736608ef1e3c8361389ed873e657961626cf658d9306f4623f55c3eea17c6",
        "edited": False}
EVIDENCE = {
    "stage3a_results_record": "d7b02e734167021a57759f0ac849a7572c1b2400db9bf6aec6801edc37fc03b3",
    "stage3a_addendum_1": "1848deb0bb93bbdd70062ca1e0d1598eb18b07afa1a2d10b548aa562b3bb9e9f",
    "stage3a_analysis_manifest": "1319041caaec48ce1672f87e6e9b1dab7b4c85fe1c39daafa3bb91073f4c8950",
    "stage3a_diag_manifest_post_hoc": "ec2f479b9448290dbc051945bce9dfd945d13e70d5526d93e1ff1e0247ab61f0",
}
STAGE_3A_R = {
    "id": "3A-R",
    "status": "exploratory; sets no hypothesis; feeds nothing into Stage 3B",
    "design": "Specification v3.0 STAGE_3A rule, unchanged: clean, 10 singles, 29 pairs, 11 ladder steps; "
              "51 conditions, 143 realisations, 7,436 rows per subject",
    "recentre": {
        "applies_to": "every combination condition that contains hpf_hz (10 pairs and all 11 ladder steps = 21 conditions)",
        "position": "immediately after the analog high-pass (after the analog low-pass when both are present), "
                    "before noise, sampling, quantisation and clipping",
        "level": "the subject's clean mean level, SubjectReference.mean_level (the v2.0 clip-limit centre)",
        "not_applied_to": "clean, the 10 singles, the 19 pairs without hpf_hz (these use the package unchanged)",
        "package_files_changed": False,
    },
    "cohort": "the 458 signed Phase-2 subjects (selected cohort fbc45cac...), each recording opened once more",
    "gate": "as F3A s.4 (protected = the 580 Phase-3 positions and the 5 pilots; reserve_ids.txt not read)",
    "settings": "Phase-2 effective study unchanged; noise seeds 20261014 + realisation (20261014-20261018); no new seed",
    "reproducibility_gates": [
        "pilot clean + 10 singles vs the locked Phase-2 predictions (assembled dfb7673c...), max |difference| <= 1e-6 mmHg",
        "pilot 19 pairs without hpf_hz vs the locked Stage-3A predictions (assembled cf5d54d8...), max |difference| <= 1e-6 mmHg",
    ],
    "checks_reported_not_gating": [
        "failed windows per condition, compared with Stage 3A",
        "per re-centred condition: dMAE Stage 3A-R minus dMAE Stage 3A (paired, same bootstrap)",
    ],
    "analysis": "as P3A-ANALYSIS-01 (singles, pairs with interaction, ladder; cf primary, cal descriptive; intervals only)",
    "pi_decisions_carried_from_3A": ["cf primary, cal descriptive", "repro tolerance 1e-6 mmHg",
                                     "device = locked Phase-2 run's device", "intervals only, no labels"],
    "known_limits": [
        "the re-centring level is the subject's own clean mean level: an idealised bias network that restores exactly "
        "the operating point the clean signal had",
        "the hypothesis levels were chosen on these same 458 subjects; interactions are on the MAE scale",
    ],
}
SEEDS_NEW: list = []


def check(v30_path):
    h = hashlib.sha256(open(v30_path, "rb").read()).hexdigest()
    ok = h == BASE["sha256"]
    print(f"v3.0 file: {'matches' if ok else 'DIFFERS FROM'} the pinned SHA-256")
    print(f"Stage 3A-R: {STAGE_3A_R['recentre']['applies_to']}; new seeds: {len(SEEDS_NEW)}")
    print("STAGE_3AR_FREEZABLE:", "yes" if ok else "no")
    return 0 if ok else 2


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "check" and sys.argv[2] == "--v30":
        raise SystemExit(check(sys.argv[3]))
    print(__doc__)
