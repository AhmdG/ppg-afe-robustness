"""
AFE/BP STUDY - SPECIFICATION v3.0
=================================
Binding once the PI signs freeze note F3B, which cites this file's SHA-256. Any change after that is a new version.
Contract for Phase 3 of the PulseDB/VitalDB BP-model AFE-degradation study.

Relation to v2.0
----------------
* v2.0 (afe_bp_specification_v2_0.py) stays the contract for Phases 1-2 and is NOT edited.
* Everything v3.0 does not change is taken from v2.0 by a hash-pinned import (load_v2),
  so "unchanged from v2.0" is checked mechanically, not by copying text.
* v3.0 adds: the Phase-3 cohort rules, the second-order filter reference, the Stage-3B
  condition list, the two confirmatory families (A, C10), the pre-specified descriptive
  results, and the Stage-3A exploratory arm.

Governing
---------
* Phase-3 protocol (the Claude doc, exported to .md at freeze; its SHA-256 is cited by F3B).
* p3_protocol_FROZEN.yaml, generated from this file by P3-PROTOCOL-01 and cross-checked field by field.
* Stage 3A is frozen by note F3A, Stage 3B by note F3B. Neither waits for the other.

Freeze rule
-----------
`python -I afe_bp_specification_v3_0.py check --v2 <path> --out-root <dir>` writes a report.
Stage 3B may be frozen only when the report says  STAGE_3B_FREEZABLE: yes
(no open decision, no unresolved unknown, internal consistency checks pass).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import secrets
import sys
from pathlib import Path

SPEC_VERSION = "3.0"

# ---------------------------------------------------------------------------
# 0. CARRIED OVER FROM v2.0 (hash-pinned)
# ---------------------------------------------------------------------------
V2_FILENAME = "afe_bp_specification_v2_0.py"
V2_SHA256 = "367e509725f84e3136f2cb9b44e9a7b71c29716205284f747cc2d4d0dee3eac8"
# Carried over unchanged: MODEL (frozen networks, hashes), PREPROC (digital chain),
# CALIBRATION (earliest-segment one-point, 50 even queries, cal_rep oracle), VIRTUAL_AFE
# (grids, first-order filters, stage order, noise/quantiser/clip definitions, references),
# METRICS (per-subject then macro, paired bootstrap B = 2000, 95 % percentile),
# DECISIONS (conservative headline rule), NOISE_DEFINITION, QUANTIZATION_DEFINITION.
# NOT carried over: DataSpec expected_n_* (Phase-1 set), PHASE2_PLAN, EXPERIMENTS register.

PHASE2_RECORD_CHAIN = {
    "frozen_protocol": "964f537d1b94d6a99733baf9d49f41174b78015a1761fc1312ec1c604ff147a7",
    "freeze_record": "187af427119b9800b7a8fcf92d96fdeec5e49a041cd794eb3e0050313ca41c20",
    "results_record": "d9b851cd75ca199e64f61350abb0bb86f705bca56ddb6263173af9499ca41274",
    "addendum_1": "3c8a55721a209ed5b08cb31fc4c5cdcdc582db1b1552b3c4f8f3cdf574585f2e",
    "sensitivity_freeze": "9942de6bfecab6a7ffa8e0ba1c5c78b39713c629455832e212186a94b697c667",
    "addendum_2": "e5f5f48709014ef3fd7ab937951512719ec541868db95586a1924883b953e6bb",
    "execution_freeze_note": "9e3394bda66afb1f218655c9365a8ff508e5df838d6b84a79c7b0c51bf36b28d",
    "analysis_manifest": "c95eda852190ed3731b0d401ee1a45c3edf9548dc2d7fa350a1892a187f1b12f",
    "p2_analyze_py": "66cc9c7c7424852c5c25d0f5f6b2b1be381acfb14bee70ed42ddef5181935fa0",
    "p2_sensitivity_py": "94f6097fc111d0566209f2db42d597f89e0aa9edec50634dfde4a1c5108b83fd",
    "sens_compare_manifest": "7f45e2285191effc38862713db270cccb0aa87e827b95423dc3b1e11167c55b1",
}
ERRATA = (
    "Results record s.7 gives p2_analyze.py as '66cc9c7c...0291fa0'; the full value in the signed "
    "execution freeze note (line 24) is 66cc9c7c...81935fa0, equal to the analysis manifest. "
    "Typo in the shortened form; the signed record stays unchanged.",
)

# ---------------------------------------------------------------------------
# 1. DECISIONS (PI). None = open. Stage 3B cannot be frozen while any 3B item is None.
# ---------------------------------------------------------------------------
DECISIONS_SETTLED = {          # PI, 24.11.2026
    "D-3": "second model moved to Phase 4",
    "D-4": "Stage 3A and 3B independent; 3A exploratory only",
    "D-5": "confirmatory: Family A (A1-A2) and Family C10, claimed separately",
    "D-6": "A at 6 Hz; C one grid step milder than the cal-mode tolerated level",
    "D-8": "positions left unscreened when N_target is reached stay closed (Phase-3 reserve)",
    "D-10": "pool counts from signed records; identifier list built by the PI only",
    "D-14": "power simulation done (p3_powersim_20261124T112913Z_720bf766)",
    "D-15": "C10; SBP LP 6 Hz and SBP clip 0.9 (cal) descriptive",
    "D-19": "N_target = 290 eligible; stop rule as in Phase 2",
}
DECISIONS_OPEN_3B = {          # None = open. All filled by the PI on 24.11.2026.
    "D-1": "yes: afe_bp_specification_v3_0.py is the Phase-3 contract; v2.0 stays unedited",
    "D-9": ("does not block 3B: run the CalBased check if the subset file can be obtained before F3B; "
            "otherwise record it as a limitation (G0 item 1 does not depend on it)"),
    "D-11": {"bootstrap_seed": 20261014, "noise_seed_base": 20261201},   # noise reps 0-4 -> 20261201-20261205
    "D-12": "report only; no numeric cut-off for d_bias or d_r",
    "D-13": "none",
    "D-16": "yes: the 500-subject Phase-2 reserve is released for Phase 3",
    "D-17": {
        "scheme": ("one permutation of all 580 (500 reserve + Phase-2 order positions 801-880); ids sorted "
                   "ascending, PCG64(seed).random_raw uint64 keys, stable argsort (as Phase 2)"),
        "seed": 20261210,
        "tool": "P3-ORDER-01 v1.0, p3plan/p3_make_order.py",
        "tool_sha256": "fd363cea1d907bca11add25ae114276df8115df6cfa3a3f486456a5a2287c438",
        "run": "runs/p3_freeze/p3_screening_order_20261124T124222Z_1f7ee968 (2026-11-24 12:42:22 UTC, recordings accessed 0)",
        "pool_sorted_sha256": "6f20343e5fd41da7d196e912ef3d4bdc2301beeb0c9a5a1c88ae9d12aa1e1f9d",
        "file_sha256": "402b939c263dad61a20f2f5621e223c06ea14e14ad428e2e57bec8a924f1b3cd",
        "counts": {"reserve": 500, "phase2_order": 880, "pilots": 5, "phase2_screened_excluded": 800,
                   "unscreened_included": 80, "pool": 580, "batches": "12 of 50 (last 30)"},
        "self_checks": "six of six true (PI)",
        "numpy_version": "2.2.3",
        "inputs_sha256": {   # signed Phase-2 allocation lists, as in the frozen Phase-2 protocol `allocation.hashes`
            "phase2_reserve_ids": "33cec8358aeae6241fc4c3e8c387ad6310180a67bc5d096e1c3cb954eb0c835f",
            "phase2_screening_order": "e9abad346f1602351b571eb5ddb6375d2c42916a30421580dbaf59266a598bb7",
            "phase2_pilots": "fca2b0ef8aeb12f6be13ae5cfdb59aa9a2b99aab8ddb8881309e8b9a03aa9303",
        },
    },
    "D-18": "no correction across the two family claims; state <= 2.5 % per family and <= 5 % across both",
}
DECISIONS_OPEN_3A = {
    "D-2": "both: all 15 pairs and the 6-step joint ladder",
    "D-7": 1,      # first order: combination levels are the Phase-2 hypothesis levels, defined with first order
}

# ---------------------------------------------------------------------------
# 2. UNKNOWNS that must be resolved from files before freezing
# ---------------------------------------------------------------------------
UNKNOWNS_3B = {
    # Verified from p2exec/p2_sensitivity.py (P2-SENS-01 v1.0, 94f6097f...): S4 changes exactly the study
    # key afe.filter_order (1 -> 2) through the package registry experiments/sensitivity.py
    # (pinned there at edebc630205aa4d7824ba4f53d63af42950dcb2c055760fc9462e95fdf7850e2), and the
    # package's unchanged AFE applies it. A1-A2 and A3-A4 test exactly this filter.
    "S4_registry_key": {"key": "afe.filter_order", "main": 1, "S4": 2,
                        "registry": "pulsedb_afe/experiments/sensitivity.py",
                        "registry_sha256": "edebc630205aa4d7824ba4f53d63af42950dcb2c055760fc9462e95fdf7850e2"},
    # Read from the package code (PI attachments, 24.11.2026):
    "S4_filter_definition": {
        "chain": ("experiments/design.py: AFEConfig(analog_order=int(study['afe']['filter_order']), "
                  "analog_lp_hz | analog_hp_hz = level)  ->  afe/virtual_afe.py: make_analog_lowpass / "
                  "make_analog_highpass(fc, fs_nominal, analog_order), apply_causal  ->  afe/analog_filters.py"),
        "design": ("scipy.signal.butter(N=analog_order, Wn=fc_hz, btype='low'|'high', fs=125.0, output='sos'): "
                   "digital Butterworth by bilinear transform with frequency pre-warping (-3.01 dB exactly at fc); "
                   "order 2 = one biquad, Q = 1/sqrt(2); order 1 = single pole"),
        "application": ("causal sosfilt over the WHOLE raw context, state initialised to the steady state of "
                        "x[0] (zi = sosfilt_zi(sos) * x[0]); low-pass then high-pass; then the frozen digital chain"),
        "scope": ("analog_order is used only to build the LP/HP filters; clean is a strict bypass and noise, "
                  "sampling, quantisation and clipping ignore it"),
    },
}
# Files of the filter chain (relative to the package root .../pulsedb_afe_v0.4.1/pulsedb_afe).
# Hashes of the copies the PI attached; `check --pkg-root` verifies them on the machine.
FILTER_CHAIN_SHA256 = {
    "experiments/design.py": "fc196e02806fcd693c3614829354afd48b724e62ccf9dc5cd566a3f6d0b8c50f",
    "afe/virtual_afe.py": "da3d3ca21e927abf136d6a0b0988c8d194b92b7c3e1d8748de55457c615cf744",
    "afe/analog_filters.py": "cb2951b3b56fe2f3f0e869b7884b2a534456c285d6990e005258e855925fb305",
    "experiments/sensitivity.py": "edebc630205aa4d7824ba4f53d63af42950dcb2c055760fc9462e95fdf7850e2",
}
# Numeric fingerprint of the second-order designs tested in 3B (fs = 125 Hz), computed with
# scipy.signal.butter; `check` recomputes them with the machine's scipy (tolerance 1e-12).
S4_SOS_REFERENCE = {
    "lpf2_hz=6":    [[0.018650396227835, 0.03730079245567, 0.018650396227835,
                      1.0, -1.5782361784962056, 0.6528377634075456]],
    "hpf2_hz=0.1":  [[0.9964520026994654, -1.9929040053989309, 0.9964520026994654,
                      1.0, -1.9928914170744698, 0.992916593723392]],
    "hpf2_hz=0.25": [[0.991153595101663, -1.982307190203326, 0.991153595101663,
                      1.0, -1.9822289297925284, 0.9823854506141251]],
}

PLANNING_SEED_NOT_FOR_REUSE = 20261124     # power simulation only; never a Phase-3 seed
SEEDS_IN_USE = {                           # PI, 24.11.2026: never reused for another purpose
    "phase2_bootstrap_and_noise_base (reps 0-4)": tuple(range(20261014, 20261019)),
    "phase2_allocation": (20261116,),
    "phase3_planning_simulation": (20261124,),
    "phase3_noise_base (reps 0-4)": tuple(range(20261201, 20261206)),
    "phase3_screening_order": (20261210,),
}
# The Phase-3 bootstrap deliberately keeps 20261014 for the same purpose (bootstrap), per D-11.

# ---------------------------------------------------------------------------
# 3. STAGE 3B COHORT
# ---------------------------------------------------------------------------
COHORT_3B = {
    "candidate_folder": ""
                        "PulseDB_Vital_phase2_candidates_1385",
    "never_use_folder": "PulseDB_Vital_selected",
    "pool_size": 580,                       # 500 reserve + 80 unscreened (batches 17-18); PI, signed records
    "pool_parts": {"phase2_reserve": 500, "phase2_unscreened_batches_17_18": 80},
    "excluded": ("144 Phase-1 subjects", "800 Phase-2 screened positions (incl. 4 unclassified)",
                 "5 Phase-2 pilots"),
    "lineage_gate": "G0 items 1-2 of v2.0 LINEAGE_GATE on all 580 before screening; CalBased per D-9",
    "eligibility": "ELIGIBILITY_3B below (Phase-2 rules carried over unchanged)",
    "screening_order": "D-17: one permutation of all 580, seed 20261210, file SHA-256 402b939c...e14ad428e2e57bec8a924f1b3cd",
    "N_target": 290,
    "stop_rule": "stop at the 290th eligible subject; if the 580 run out first, stop and return to "
                 "the PI for a scientific decision",
    "phase3_reserve": "positions not yet screened when 290 is reached stay closed in Phase 3",
    "expected_screened": "median 504 (95 % 467-543) at p = 0.575; median 536 (496-580) at p = 0.540",
    "pilot": "2 subjects (first two of the order, counted in the 290), then the rest in a new folder",
    "batches": {"size": 50, "n": 12, "last": 30},
}

# Eligibility: the Phase-2 rules, unchanged, applied by the unchanged Phase-2 screening code
# (p2screen/p2_screen_v1_1.py screen_file / screen_batch, SHA-256 below).
ELIGIBILITY_3B = {
    "source": "Phase-2 frozen protocol, section `eligibility` (964f537d...ff147a7), carried over unchanged",
    "screening_decisions_note": {"ids": ("D-S1", "D-S2"),
                                 "sha256": "c275d7d67676ddee2cad5eca972d2030c7e63f36a39e7b6818ba8f5a6c3cac58"},
    "subject_minimum_eligible_windows": 52,
    "maximum_unresolved_fraction": 0.05,          # per batch, denominator = batch size (p2_rules.batch_unresolved_stop)
    "label_use": "finite mask only; no BP value influences eligibility or selection",
    "case_rule": "EXCLUDE_MULTIPLE_CASES; UNRESOLVED_CASE_IDENTITY counts toward the unresolved limit",
    "identity": "SubjectID single-valued and equal to the filename identity",
    "single_window_files": "D-S1: INELIGIBLE_SINGLE_WINDOW",
    "stop": "at the subject who brings the eligible count to N_target; later positions stay NOT_ASSESSED (unopened)",
    "screening_code_sha256": {
        "p2screen/p2_screen_v1_1.py": "4bcff5ceabbb4d45e597ea40bd0567a2ecfb8a5fe673ab4a4346e9debb541657",
        "p2plan/p2_guard.py": "9b97bfbf15167bf3563b37925dd5660330cf69630419514d1b18803c0532282c",
        "p2plan/p2_rules.py": "22e6da13e9738f50ebc7abcb83408bfcd3c6f782800be9ac8a29df1b20908153",
        "p2plan/p2_case_label_check.py": "3f18889d90efb1a4fa2c2762a85f5808428ac9290107d87621f3032b54535d3f",
    },
}

# Recording gate: p2plan/p2_guard.RecordingGate reused UNCHANGED, with this mapping of its parameters (PI, 24.11.2026):
GATE_MAPPING_3B = {
    "protocol_path": "p3_protocol_FROZEN.yaml (generated from this spec; `status: FROZEN`; hash cited by F3B)",
    "screening_order": "the Phase-3 order (p3_screening_order.txt, 402b939c...), hash checked first",
    "reserve_ids": ("the PROTECTED set = Phase-2 screening-order positions 1-800 (despite the parameter name), "
                    "from the signed Phase-2 allocation folder, screening_order.txt checked against e9abad34..."),
    "pilots": "the 5 Phase-2 pilots, pilots.txt checked against fca2b0ef...",
    "stage_ids": "the current Phase-3 batch",
    "preconditions": "protected set = 805 (800 + 5); Phase-3 order has 580 distinct ids; order and protected set disjoint",
    "phase2_allocation_folder": "p2_allocation_execute_20261119T093001Z_303e141e",
    "reserve_ids_txt": "not read at runtime (the reserve is released; its members are in the Phase-3 order)",
}
PROTOCOL_YAML_NAME = "p3_protocol_FROZEN.yaml"

# ---------------------------------------------------------------------------
# 4. STAGE 3B CONDITIONS (applied with v2.0 VIRTUAL_AFE unless filter_order says otherwise)
# ---------------------------------------------------------------------------
# cid convention: first order as in Phase 2 ("lpf_hz=6"); second order "lpf2_hz=6", "hpf2_hz=0.1".
CONDITIONS_3B = (
    {"cid": "clean",        "param": None,       "level": None,  "filter_order": None},
    {"cid": "lpf2_hz=6",    "param": "lpf_hz",   "level": 6.0,   "filter_order": 2},
    {"cid": "hpf2_hz=0.1",  "param": "hpf_hz",   "level": 0.1,   "filter_order": 2},
    {"cid": "hpf2_hz=0.25", "param": "hpf_hz",   "level": 0.25,  "filter_order": 2},
    {"cid": "lpf_hz=6",     "param": "lpf_hz",   "level": 6.0,   "filter_order": 1},
    {"cid": "hpf_hz=0.05",  "param": "hpf_hz",   "level": 0.05,  "filter_order": 1},
    {"cid": "hpf_hz=0.25",  "param": "hpf_hz",   "level": 0.25,  "filter_order": 1},
    {"cid": "snr_db=20",    "param": "snr_db",   "level": 20.0,  "filter_order": None},
    {"cid": "fs_hz=31.25",  "param": "fs_hz",    "level": 31.25, "filter_order": None},
    {"cid": "bits=6",       "param": "bits",     "level": 6,     "filter_order": None},
    {"cid": "bits=5",       "param": "bits",     "level": 5,     "filter_order": None},
    {"cid": "clip_rel=0.9", "param": "clip_rel", "level": 0.9,   "filter_order": None},
    {"cid": "clip_rel=0.8", "param": "clip_rel", "level": 0.8,   "filter_order": None},
)
DESCRIPTIVE_EXTRA_CONDITIONS_3B = ()   # PI may add before F3B (e.g. the full Phase-2 grid); none now

STUDY_OVERRIDES_3B = {   # applied to the frozen package config/study.yaml (036d05ff...), nothing else changed
    "study_1_first_order": {"afe.seed_mode": "spec_literal", "afe.random_seed_base": 20261201},
    "study_2_second_order": {"afe.seed_mode": "spec_literal", "afe.random_seed_base": 20261201, "afe.filter_order": 2},
    "second_order_cids_renamed": {"lpf_hz=6": "lpf2_hz=6", "hpf_hz=0.1": "hpf2_hz=0.1", "hpf_hz=0.25": "hpf2_hz=0.25"},
    "clean_check": "study-2 clean predictions must equal study-1 clean predictions exactly; study-2 clean rows dropped",
}

MODES = {"cf": "calibration_free", "cal": "one_point_earliest_segment", "cal_rep": "one_point_representative_ORACLE"}

# ---------------------------------------------------------------------------
# 5. STAGE 3B HYPOTHESES: two families, each its own intersection-union conjunction
# ---------------------------------------------------------------------------
MARGIN_MMHG = 1.0
HYPOTHESIS_RULE = ("confirmed iff the upper bound of the 95 % subject-level paired-bootstrap percentile "
                   "interval of dMAE(condition) - MAE(clean), same mode, is < +1.0 mmHg")
FAMILIES_3B = {
    "A": {   # second-order analog low-pass, calibration-free
        "claim": "second-order low-pass at 6 Hz preserves calibration-free MAE within +1.0 mmHg",
        "cells": (
            {"id": "A1", "target": "SBP", "cid": "lpf2_hz=6", "mode": "cf"},
            {"id": "A2", "target": "DBP", "cid": "lpf2_hz=6", "mode": "cf"},
        ),
        "planning_power_N290": {"observed": 0.986, "pessimistic": 0.724},
    },
    "C10": {  # one-point calibration, one grid step milder than the Phase-2 cal-mode tolerated level
        "claim": "one-point calibration (earliest segment) preserves MAE within +1.0 mmHg at these 10 levels",
        "cells": (
            {"id": "C1",  "target": "SBP", "cid": "hpf_hz=0.05",  "mode": "cal"},
            {"id": "C2",  "target": "SBP", "cid": "snr_db=20",    "mode": "cal"},
            {"id": "C3",  "target": "SBP", "cid": "fs_hz=31.25",  "mode": "cal"},
            {"id": "C4",  "target": "SBP", "cid": "bits=6",       "mode": "cal"},
            {"id": "C5",  "target": "DBP", "cid": "lpf_hz=6",     "mode": "cal"},
            {"id": "C6",  "target": "DBP", "cid": "hpf_hz=0.25",  "mode": "cal"},
            {"id": "C7",  "target": "DBP", "cid": "snr_db=20",    "mode": "cal"},
            {"id": "C8",  "target": "DBP", "cid": "fs_hz=31.25",  "mode": "cal"},
            {"id": "C9",  "target": "DBP", "cid": "bits=5",       "mode": "cal"},
            {"id": "C10", "target": "DBP", "cid": "clip_rel=0.8", "mode": "cal"},
        ),
        "planning_power_N290": {"observed": 0.993, "pessimistic": 0.821},
        "subset_rationale": ("C12 minus SBP lpf_hz=6 (cal) and SBP clip_rel=0.9 (cal). Recorded 24.11.2026 before "
                             "the resampling simulation: by normal approximation from the Phase-2 interval widths "
                             "these two cells need 246 and 169 subjects for 90 % power, and have power 0.54 and "
                             "0.79 at N = 333 with dMAE at the Phase-2 upper bound. The claim covers these 10 cells only."),
    },
}
FAMILY_CLAIM_RULE = "a family claim holds iff every cell of that family is confirmed; families are claimed separately"
MULTIPLICITY = ("per family: false-confirmation risk <= 2.5 % (one-sided upper bound); across the two family "
                "claims <= 5 % (Bonferroni). Correction across families: per D-18.")

DESCRIPTIVE_3B = (   # pre-specified, reported with dMAE and 95 % interval, no hypothesis
    {"id": "A3", "target": "SBP", "cid": "hpf2_hz=0.1",  "mode": "cf"},
    {"id": "A4", "target": "DBP", "cid": "hpf2_hz=0.25", "mode": "cf"},
    {"id": "Cd1", "target": "SBP", "cid": "lpf_hz=6",     "mode": "cal"},
    {"id": "Cd2", "target": "SBP", "cid": "clip_rel=0.9", "mode": "cal"},
)
REPORTED_FOR_EVERY_CELL = ("dMAE", "95 % interval", "d_MAE_centered", "d_bias", "d_pearson_within_subject",
                           "d_pred_std", "in-band pulsatile SNR next to SNR_added", "E0 items (b)-(d) on clean 3B data")
WORDING_RULES = "v2.0 NOISE_DEFINITION and QUANTIZATION_DEFINITION; Addendum 1 s.1-s.2 wording"

# ---------------------------------------------------------------------------
# 6. PLANNING BASIS (not evidence)
# ---------------------------------------------------------------------------
PLANNING = {
    "run": "p3_powersim_20261124T112913Z_720bf766",
    "manifest_sha256": "9fa10483f0ff9ac9bab30d90b6cbeec6ab9b7a02ec1dcadf66cbabe2c5f999ed",
    "script": "P3-POWER-01 v0.2 (ce2211d56122aeb443550b9333c36e27436aea7bd2350c6c79a5037700317d6e)",
    "config": "8b3efb706917636fcd706aa9fcc1ddaefc2f15716f9cd2b95ce7dbdf3252d1d4",
    "inputs": {"main_per_subject": "069491cedeb2b90fb12ca5c29748590e998a70d3cea100da5d522b2f343a9db5",
               "s4_per_subject": "b8927236e5f5a5c9c730458450f51a4435b80b27d71fe638261c666a2b5277cc"},
    "seed": PLANNING_SEED_NOT_FOR_REUSE,
    "reachability_290": {"p=0.575": 0.9999, "p=0.540": 0.9762},
}

# ---------------------------------------------------------------------------
# 7. STAGE 3A (exploratory only; feeds nothing into 3B)
# ---------------------------------------------------------------------------
STAGE_3A = {
    "cohort": "the 458 signed Phase-2 subjects (already opened)",
    "arm": "combined degradations (D-2): 15 pairs at the Phase-2 hypothesis levels per target, and a "
           "6-step joint ladder at grid index min(k, hypothesis index)",
    "hypothesis_index": {"SBP": {"lpf_hz": 6, "hpf_hz": 1, "snr_db": 4, "fs_hz": 4, "bits": 4, "clip_rel": 2},
                         "DBP": {"lpf_hz": 6, "hpf_hz": 2, "snr_db": 5, "fs_hz": 4, "bits": 5, "clip_rel": 3}},
    "filter_order_in_combinations": 1,   # D-7; a 2nd-order LP at 4 Hz alone exceeds the margin and would mask interactions
    "noise_seed_base": "as Phase 2 (20261014), so singles reproduce the locked Phase-2 run",
    "frozen_by": "F3A",
}

KNOWN_LIMITS_V3 = """
 L1-L7 of v2.0 apply.
 L8  Family A tests the S4 second-order implementation only; other filter families are not covered.
 L9  C10 covers 10 calibration cells one grid step milder than the Phase-2 cal-mode tolerated levels.
 L10 The Phase-3 pool is the last never-opened part of the candidate folder; combinations get no
     confirmatory test in Phase 3.
 L11 Hypothesis levels were chosen on Phase-2 data, so Phase-2 estimates are optimistic for them
     (selection); the planning run's pessimistic scenario is a stress test for that.
"""


# ---------------------------------------------------------------------------
# 8. CHECK
# ---------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_v2(path: str):
    p = Path(path).resolve()
    if _sha(p) != V2_SHA256:
        raise SystemExit(f"ERROR: {p.name} SHA-256 is not the pinned v2.0 value")
    spec = importlib.util.spec_from_file_location("afe_bp_specification_v2_0", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # needed for dataclasses with postponed annotations
    spec.loader.exec_module(mod)
    return mod


def consistency(v2) -> list[str]:
    errs = []
    cids = [c["cid"] for c in CONDITIONS_3B]
    if len(set(cids)) != len(cids):
        errs.append("duplicate cid in CONDITIONS_3B")
    grids = {"lpf_hz": v2.VIRTUAL_AFE.lpf_hz_grid, "hpf_hz": v2.VIRTUAL_AFE.hpf_hz_grid,
             "snr_db": v2.VIRTUAL_AFE.added_snr_db_grid, "fs_hz": v2.VIRTUAL_AFE.acquisition_fs_hz_grid,
             "bits": v2.VIRTUAL_AFE.quantizer_bits_grid, "clip_rel": v2.VIRTUAL_AFE.clip_level_rel_grid}
    for c in CONDITIONS_3B:
        if c["param"] and c["level"] not in grids[c["param"]]:
            errs.append(f"{c['cid']}: level not on the v2.0 grid")
    cells = [x for f in FAMILIES_3B.values() for x in f["cells"]] + list(DESCRIPTIVE_3B)
    ids = [x["id"] for x in cells]
    if len(set(ids)) != len(ids):
        errs.append("duplicate cell id")
    for x in cells:
        if x["cid"] not in cids:
            errs.append(f"{x['id']}: cid {x['cid']} not in CONDITIONS_3B")
        if x["mode"] not in MODES:
            errs.append(f"{x['id']}: unknown mode")
    if v2.METRICS.bootstrap_repetitions != 2000:
        errs.append("v2.0 bootstrap repetitions differ from 2000")
    if (v2.MODEL.sha256_sbp, v2.MODEL.sha256_dbp) != (
            "2b047a8527f393cd2d694fe5dc8d7e7605f1cfc5e04a791b8fdddd4ba90ae37b",
            "088b68e3fa0ed0cdd8f0ccaa0df4c09cc5881f6c9e34b5c6ab007bec28cbe520"):
        errs.append("model hashes differ from the frozen networks")
    all_seeds = [s for v in SEEDS_IN_USE.values() for s in v]
    if len(all_seeds) != len(set(all_seeds)):
        errs.append("SEEDS_IN_USE: one seed listed for two purposes")
    d11 = DECISIONS_OPEN_3B.get("D-11")
    if isinstance(d11, dict):
        reps = v2.VIRTUAL_AFE.noise_repetitions
        noise = tuple(range(d11["noise_seed_base"], d11["noise_seed_base"] + reps))
        if noise != SEEDS_IN_USE["phase3_noise_base (reps 0-4)"]:
            errs.append("D-11 noise seeds differ from SEEDS_IN_USE")
        if d11["bootstrap_seed"] != v2.METRICS.bootstrap_seed:
            errs.append("D-11 bootstrap seed differs from v2.0 (D-11 keeps 20261014)")
    d17 = DECISIONS_OPEN_3B.get("D-17")
    if isinstance(d17, dict):
        if (d17.get("seed"),) != SEEDS_IN_USE["phase3_screening_order"]:
            errs.append("D-17 seed differs from SEEDS_IN_USE")
        c = d17.get("counts", {})
        if c.get("pool") != COHORT_3B["pool_size"] or c.get("reserve", 0) + c.get("unscreened_included", 0) != c.get("pool"):
            errs.append("D-17 counts inconsistent with the pool")
        if c.get("phase2_order", 0) - c.get("phase2_screened_excluded", 0) != c.get("unscreened_included"):
            errs.append("D-17: Phase-2 order minus screened differs from the unscreened count")
    if COHORT_3B["N_target"] > COHORT_3B["pool_size"]:
        errs.append("N_target exceeds the pool")
    return errs


def filter_chain(pkg_root: str | None) -> tuple[list[str], list[str]]:
    """Verify the filter-chain files and recompute the second-order designs. Returns (lines, problems)."""
    lines, probs = [], []
    if not pkg_root:
        return ["filter chain: not verified (no --pkg-root)"], ["filter chain not verified"]
    root = Path(pkg_root)
    for rel, want in FILTER_CHAIN_SHA256.items():
        p = root / rel
        ok = p.is_file() and _sha(p) == want
        lines.append(f"filter chain {rel}: {'ok' if ok else 'MISMATCH or missing'}")
        if not ok:
            probs.append(f"{rel} differs from its pinned hash")
    try:
        import numpy as np
        import scipy
        from scipy.signal import butter
    except ImportError:
        return lines + ["scipy not importable"], probs + ["scipy not importable"]
    lines.append(f"scipy {scipy.__version__}, numpy {np.__version__}")
    for cid, ref in S4_SOS_REFERENCE.items():
        c = next(x for x in CONDITIONS_3B if x["cid"] == cid)
        sos = butter(N=c["filter_order"], Wn=c["level"], btype="low" if c["param"] == "lpf_hz" else "high",
                     fs=125.0, output="sos")
        d = float(np.max(np.abs(sos - np.asarray(ref))))
        lines.append(f"second-order design {cid}: max |diff| {d:.1e}")
        if not d < 1e-12:
            probs.append(f"{cid}: recomputed design differs from the reference")
    return lines, probs


def check(args) -> int:
    v2 = load_v2(args.v2)
    errs = consistency(v2)
    chain_lines, chain_probs = filter_chain(args.pkg_root)
    open3b = [k for k, v in DECISIONS_OPEN_3B.items() if v is None]
    open3a = [k for k, v in DECISIONS_OPEN_3A.items() if v is None]
    unk = [k for k, v in UNKNOWNS_3B.items() if v is None]
    unk3a = unk if DECISIONS_OPEN_3A.get("D-7") == 2 else []   # 3A needs S4 only with 2nd-order combos
    lines = [f"spec v{SPEC_VERSION}  (this file sha256 {_sha(Path(__file__).resolve())})",
             f"v2.0 pinned and verified: {V2_SHA256}",
             f"conditions 3B: {len(CONDITIONS_3B)}; family A: {len(FAMILIES_3B['A']['cells'])} cells; "
             f"family C10: {len(FAMILIES_3B['C10']['cells'])} cells; descriptive: {len(DESCRIPTIVE_3B)}",
             f"N_target {COHORT_3B['N_target']} of pool {COHORT_3B['pool_size']}",
             "consistency errors: " + (", ".join(errs) if errs else "none"),
             "open decisions for 3B: " + (", ".join(open3b) if open3b else "none"),
             "unresolved unknowns for 3B: " + (", ".join(unk) if unk else "none"),
             "open decisions for 3A: " + (", ".join(open3a) if open3a else "none"),
             *chain_lines,
             "filter-chain problems: " + (", ".join(chain_probs) if chain_probs else "none"),
             f"STAGE_3B_FREEZABLE: {'yes' if not (errs or open3b or unk or chain_probs) else 'no'}",
             f"STAGE_3A_FREEZABLE: {'yes' if not (errs or open3a or unk3a) else 'no'}"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"p3_speccheck_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    out.mkdir(exist_ok=False)
    (out / "spec_check.txt").write_text(text)
    man = {"step": "spec_check", "spec_version": SPEC_VERSION,
           "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "inputs_sha256": {Path(__file__).name: _sha(Path(__file__).resolve()), V2_FILENAME: V2_SHA256},
           "recordings_opened": 0,
           "outputs_sha256": {"spec_check.txt": _sha(out / "spec_check.txt")}}
    with open(out / "run_manifest.json", "x") as f:
        json.dump(man, f, indent=2)
    print(f"written: {out}\nrun_manifest.json sha256: {_sha(out / 'run_manifest.json')}")
    return 0 if not errs else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=f"AFE/BP specification v{SPEC_VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--v2", required=True)
    c.add_argument("--out-root", required=True)
    c.add_argument("--pkg-root", default=None, help=".../pulsedb_afe_v0.4.1/pulsedb_afe (verifies the filter chain)")
    a = ap.parse_args()
    sys.exit(check(a))
