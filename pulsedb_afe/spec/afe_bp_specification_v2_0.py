"""
AFE/BP STUDY — SPECIFICATION v2.0
=================================
Supersedes v1.0 (Schrumpf pretrained model, 7-s window).  This file is the
experiment contract.  It is machine-checked against the code/config by
`check_spec_vs_config.py` and against the data lineage by `check_subject_overlap.py`.

Research question
-----------------
How much additional PPG signal degradation (analog bandwidth, high-pass corner,
added noise, acquisition rate, relative quantization, relative clipping) can a
FROZEN PPG->SBP/DBP estimator tolerate before BP estimation becomes materially
worse, and does one-point subject calibration change that tolerance?

Epistemic status — read this before citing any number
-----------------------------------------------------
PHASE 1 (done, EXPLORATORY): one-parameter-at-a-time sweeps on 144 subjects,
    43,733 eligible segments (<= 52 evaluated per subject).  The analysis was
    adjusted after a 3-subject trial and after seeing full Phase-1 output
    (see POST_HOC_DECISIONS).  Phase-1 tables are hypothesis-generating.
PHASE 2 (not run): CONFIRMATORY replication on subjects that are (a) absent
    from the training file and (b) absent from Phase 1, with the analysis plan
    below frozen BEFORE the data are touched.  Without such subjects the study
    can support only exploratory, single-dataset statements.

Principle (unchanged from v1.0)
-------------------------------
PulseDB amplitude is monitor-domain, not photodiode current or volts.  Only
dimensionless / time-domain quantities are studied: frequency, sampling rate,
relative SNR, relative quantization, relative clipping.  Volts, amperes, TIA
gain, ADC full-scale, LED current, power are deferred to the physical phase.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# 1. DATA CONTRACT
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataSpec:
    dataset_name: str = "PulseDB_v2_VitalDB"
    native_fs_hz: float = 125.0
    segment_samples: int = 1250                 # 10 s
    # Evaluation set = Delivery-A eligible set
    context_flank_segments: int = 4             # neighbours joined per side
    context_min_left: int = 1
    context_min_right: int = 1
    timestamp_tol_factor: float = 0.05          # join iff |gap - 1/fs| <= 0.05/fs
    eligibility: str = ("manifest.has_both_context==1 AND verification.pass==1 "
                        "AND verification.raw_filter_normalize_rmse<=1e-3")
    expected_n_subjects: int = 144
    expected_n_segments: int = 43733
    label_source: str = "pulsedb_outputs/e0_predictions.csv columns SBP_true, DBP_true"
    require_finite_labels: bool = True
    # LINEAGE (see LINEAGE_GATE).  Facts recorded from train_config.json:
    train_file: str = "VitalDB_Train_Subset.mat"
    test_file: str = "VitalDB_CalFree_Test_Subset.mat"
    kaggle_dataset: str = "weinanwangrutgers/pulsedb-balanced-training-and-testing"
    test_used_during_training: bool = False


LINEAGE_GATE = """
G0 (blocking for any generalisation claim; record the result in the paper):
  1. Every evaluated subject is ABSENT from VitalDB_Train_Subset.mat
     (compare person IDs: `python check_subject_overlap.py ...`).
  2. One evaluation file == one person (144 files <-> 144 persons; Subj_Name suffixes such as
     '_1' do not hide several records of one person), otherwise the subject bootstrap resamples
     records, not people.
  3. State how the 144 subjects relate to VitalDB_CalFree_Test_Subset.mat (all / subset / other).
If (1) fails the study is an in-distribution (same-subject) evaluation and must be reported as such.
"""


LINEAGE_RESULT = {
    # produced by check_subject_overlap.py on VitalDB_Train_Subset.mat (field Subset/Subject) vs the Phase-1 run
    "training_segments": 465480,
    "training_persons": 1293,
    "evaluation_names": 144, "evaluation_files": 144, "evaluation_persons": 144,
    "overlap_persons": 0,                       # G0 item 1: PASS
    "one_file_is_one_person": True,             # G0 item 2: PASS (no multi-record persons)
    "relation_to_CalFree_test_subset": None,    # G0 item 3: OPEN - state it (all / subset / other)
    "limit": "matched on PulseDB subject IDs; assumes the ID identifies a patient (not a single case/session)",
}


# ---------------------------------------------------------------------------
# 2. FROZEN MODEL + FROZEN DIGITAL CHAIN (never modified by the study)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrozenModelSpec:
    architecture: str = "PulseDB ResNet18_1D topology (own PyTorch port, strict checkpoint load)"
    source_architecture_input_channels: int = 2
    input_channels: int = 1                      # PPG_F only
    outputs: Tuple[str, str] = ("SBP", "DBP")    # two separate networks
    n_parameters_per_network: int = 3_844_417    # confirmed by test_architecture.py
    sha256_sbp: str = "2b047a8527f393cd2d694fe5dc8d7e7605f1cfc5e04a791b8fdddd4ba90ae37b"
    sha256_dbp: str = "088b68e3fa0ed0cdd8f0ccaa0df4c09cc5881f6c9e34b5c6ab007bec28cbe520"
    # training record (train_config.json) — documentation, not a tunable
    train_seed: int = 6
    train_lr: float = 1e-6
    train_batch_size: int = 32
    train_epochs: int = 100
    train_loss: str = "MSE"
    train_betas: Tuple[float, float] = (0.9, 0.999)
    train_weight_decay: float = 0.0
    weights_frozen: bool = True
    allow_finetuning: bool = False               # no weight update, ever, on evaluation data
    fallback_policy: str = ("If the E0 gate fails, report the failure; do NOT retrain on "
                            "evaluation subjects to rescue the model.")


@dataclass(frozen=True)
class PreprocessingSpec:
    """Exact digital chain the network was trained with; reproduced bit-for-bit (Check A/B)."""
    fs_hz: float = 125.0
    bandpass: str = "cheby2(N=4, rs=20 dB, Wn=[0.5, 8] Hz, bandpass, sos)"
    filter_order: int = 4
    stopband_db: float = 20.0
    band_hz: Tuple[float, float] = (0.5, 8.0)
    zero_phase: bool = True                      # sosfiltfilt over the WHOLE context, then slice
    normalisation: str = "per-window min-max on the centre segment; None if ptp<=1e-12 or non-finite"
    minmax_eps: float = 1e-12
    inference: str = "float32, model.eval(), inference_mode, batch 64, CPU or CUDA (TF32 off)"
    # frozen reproduction targets (Delivery A, validated on the full set)
    baseline_mae_sbp_mmHg: float = 12.522932875555194
    baseline_mae_dbp_mmHg: float = 7.988556453589782
    baseline_mae_tolerance_mmHg: float = 1e-3
    check_b_threshold_mmHg: float = 0.025
    wave_rmse_threshold: float = 1e-3
    stored_bridge_tol: float = 1e-15
    # Consequence to remember: per-window min-max makes pure gain changes invisible to the model.


E0_GATE = """
E0 (model integrity) — evaluate on the Phase-1 query set with NO added degradation:
  (a) Delivery-A reproduction passes (all `checks` true, exit code 0).
  (b) calibration-free MAE beats the constant-BP baseline (median of evaluation labels) for SBP and DBP.
  (c) within-subject macro Pearson > 0 and prediction spread non-degenerate.
  (d) report, do not hide: how far it beats the baselines (Phase 1: ~15 % SBP, ~14 % DBP) — every
      tolerance below is relative to a modest clean baseline.
"""


# ---------------------------------------------------------------------------
# 3. EVALUATION / CALIBRATION PROTOCOL
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationSpec:
    modes_primary: Tuple[str, str] = ("calibration_free", "one_point_earliest_segment")
    mode_exploratory: str = "one_point_representative_ORACLE"   # label closest to subject median
    order_by: str = "T[0] of each eligible segment (chronological)"
    calibration_segments_per_subject: int = 1    # the earliest eligible segment
    max_query_segments_per_subject: int = 50
    query_selection: str = "even"                # evenly spaced over remaining chronological segments
    min_query_segments: int = 1
    method: str = "output_offset_only"           # b = y_cal - yhat_cal(theta); yhat_CAL = yhat + b
    same_theta_for_calibration_and_query: bool = True
    # cal_rep uses the subject's OTHER labels => upper bound, never a deployable result.
    # cal_rep segment is removed from the query pool so both modes score identical queries.
    representative_pool_excludes_calibration: bool = True


# ---------------------------------------------------------------------------
# 4. VIRTUAL AFE (dimensionless).  Stage order: LP -> HP -> noise -> sampling -> quantisation -> clipping
#    Applied to the WHOLE raw context; the digital chain then filters the whole context and slices the centre.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VirtualAFESpec:
    filter_family: str = "first-order analog style (single pole, bilinear), causal, steady-state initialised"
    filter_order: int = 1
    lpf_hz_grid: Tuple[float, ...] = (30.0, 20.0, 15.0, 10.0, 8.0, 6.0, 4.0, 2.0)
    hpf_hz_grid: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 1.00)
    added_snr_db_grid: Tuple[float, ...] = (40.0, 30.0, 25.0, 20.0, 15.0, 10.0, 5.0)
    acquisition_fs_hz_grid: Tuple[float, ...] = (100.0, 62.5, 50.0, 31.25, 25.0)
    quantizer_bits_grid: Tuple[int, ...] = (12, 10, 8, 6, 5, 4)
    clip_level_rel_grid: Tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
    # Grids are ordered MILD -> SEVERE; tolerance scans rely on that order.
    # AMENDMENT A2 (post Phase 1): sampling frontier not reached at 25 Hz; positive-control extension:
    acquisition_fs_hz_extension: Tuple[float, ...] = (20.0, 16.0, 12.5, 10.0)
    noise_repetitions: int = 5
    random_seed_base: int = 20261014
    noise_seed: str = "SeedSequence([seed_base + rep, crc32(subject), segment_index]); centre window drawn first"
    # --- locked reference scaling (per subject, from CLEAN raw centre windows of ALL eligible segments) ---
    reference_scope: str = "subject"
    noise_reference: str = "subject"             # sigma = AC_rms_subject / 10**(SNR/20); alt 'segment' = sensitivity
    ac_rms_definition: str = "sqrt(mean over windows of per-window variance), window mean removed"
    ref_peak_pct: float = 99.9                   # clip limits: mean_level +- level * P99.9(|x - mean_level|)
    ref_range_pct: Tuple[float, float] = (0.05, 99.95)   # quantiser range = [P0.05, P99.95] of clean samples
    # sampling: causal Butterworth anti-alias (order 4, fc=0.45*fs_target) -> sample at exact instants
    #           -> resample_poly back to 125 Hz (padtype='line'); length preserved; fs_target > 125 rejected
    anti_alias_order: int = 4
    anti_alias_fc_ratio: float = 0.45
    # quantiser: N-bit mid-tread, codes [-2^(N-1), 2^(N-1)-1] (exactly 2^N levels), fixed range, saturating
    # never re-normalise a corrupted signal before the frozen model's own preprocessing
    corruption_aware_normalization: bool = True


NOISE_DEFINITION = """
SNR_added is RELATIVE: sigma = AC_rms_ref / 10**(SNR_dB/20), white Gaussian, added to the RAW context
BEFORE the digital band-pass.  Because the model keeps only 0.5-8 Hz (12 % of the 0-62.5 Hz white-noise
bandwidth), the in-band noise is ~9 dB lower than SNR_added suggests, and AC_rms_ref contains baseline
drift.  Therefore NEVER quote SNR_added as an in-band requirement; report in-band pulsatile SNR alongside it.
"""

QUANTIZATION_DEFINITION = """
Relative quantisation: N bits spread over the subject's clean raw range [P0.05, P99.95].  Conclusions are
'additional relative quantisation to N bits over the clean range caused dMAE = ...', not ADC claims.
"""


# ---------------------------------------------------------------------------
# 5. METRICS, DECISION RULES, STATISTICS
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricSpec:
    primary: Tuple[str, ...] = ("MAE_SBP", "MAE_DBP", "dMAE_SBP_vs_clean", "dMAE_DBP_vs_clean")
    secondary: Tuple[str, ...] = ("RMSE", "bias", "pearson_within_subject", "d_pearson",
                                  "pred_std", "MAE_centered", "d_MAE_centered")
    aggregation: str = "per-subject first (noise realisations averaged within subject), then macro mean over subjects"
    delta_definition: str = "paired per subject: metric(theta) - metric(clean), same mode"
    confidence_interval: str = "subject-level paired bootstrap, multinomial weights, 95 % percentile"
    bootstrap_repetitions: int = 2000
    bootstrap_seed: int = 20261014
    thresholds_mmHg: Tuple[float, ...] = (0.5, 1.0, 2.0)
    # MAE_centered removes each subject's mean error (bias-free tracking error); required because a mean
    # shift can make calibration-free dMAE negative while Pearson falls.


@dataclass(frozen=True)
class DecisionRules:
    scan: str = "mild -> severe, stop at the first violation; tolerated level = the level before it"
    headline_rule: str = "conservative: 95 % CI upper bound of dMAE < threshold (calibration-free, SBP and DBP separately)"
    companion_rules: Tuple[str, ...] = ("point (macro dMAE < threshold)", "centered (bias-free dMAE < threshold)")
    headline_mode: str = "calibration_free"
    all_means: str = ("'ALL' = no violation anywhere on the grid: the tolerance is only BOUNDED BELOW by the most "
                      "severe level tested; never write it as the frontier")
    non_monotone: str = "flagged; any non-monotone headline rule is reported as such, not smoothed"
    multiplicity: str = ("37 conditions x 2 targets x 3 modes: CIs are descriptive and uncorrected; the claim set "
                         "is limited to the pre-stated headline rule and thresholds")
    reading_rule: str = ("A level counts as 'tolerated' only if dMAE AND d_pearson/pred_std show no compensating "
                         "shrinkage or bias shift (check centered rule and Pearson)")


# ---------------------------------------------------------------------------
# 6. EXPERIMENT REGISTER
# ---------------------------------------------------------------------------
EXPERIMENTS = (
    ("E0_model_integrity_and_lineage", "done; G0 items 1-2 verified (LINEAGE_RESULT), item 3 open"),
    ("E1_clean_reference",             "done"),
    ("E2_one_parameter_at_a_time",     "done, exploratory (Phase 1, 37 conditions)"),
    ("E3_calibration_free_vs_one_point", "done, exploratory (cal, cal_rep)"),
    ("E2b_sampling_extension",         "planned (amendment A2: 20, 16, 12.5, 10 Hz; --only fs_hz)"),
    ("S1_S6_sensitivity_analyses",     "planned, pre-specified below"),
    ("P2_confirmatory_replication",    "planned, needs disjoint subjects"),
    ("E4_parameter_interactions",      "NOT STARTED (explicitly deferred)"),
    ("E5_requirement_frontier",        "NOT STARTED"),
    ("E6_physical_hardware_translation", "LATER"),
)

SENSITIVITY_ANALYSES = """
Each is run on the SAME subjects (or a stated fixed 48-subject subset), one change at a time, and compared
PAIRED by subject against the main run.  A choice is 'immaterial' if, for every (parameter, target) of the
calibration-free headline rule at 1 mmHg, the tolerated level moves by <= 1 grid step; otherwise the
dependence is a RESULT and is reported.
  S1  noise_reference: subject  ->  segment
  S2  reference scaling: quantiser range P0.5-P99.5 and clip peak P99.0 (vs P0.05-P99.95 / P99.9)
  S3  query_selection: even -> first
  S4  analog filter order: 1 -> 2
  S5  noise seed base: 20261014 -> an independent value; repetitions 5 -> 10
  S6  eligibility: also drop subjects with < 10 eligible segments
"""

PHASE2_PLAN = """
Frozen before any Phase-2 data are opened:
  * same model, same digital chain, same code version (git hash / package version recorded),
  * same grids, headline rule (conservative, calibration-free, 1 mmHg), same bootstrap settings,
  * Phase-2 hypotheses H_p,t: at the Phase-1 tolerated level L_p,t (table below), the 95 % CI upper bound of
    dMAE on the NEW subjects is < 1 mmHg;  for 'ALL' cases: at the most severe tested level.
  * report every hypothesis, confirmed or not; no re-tuning of levels after seeing Phase-2 data.
"""

# Exploratory Phase-1 values (calibration-free, conservative rule, 1 mmHg) used to state H_p,t.
PHASE1_TOLERATED_AT_1MMHG = {
    "SBP": {"lpf_hz": 4.0, "hpf_hz": 0.1,  "snr_db": 15.0, "fs_hz": "ALL", "bits": 5,     "clip_rel": 0.8},
    "DBP": {"lpf_hz": 4.0, "hpf_hz": 0.25, "snr_db": 10.0, "fs_hz": "ALL", "bits": "ALL", "clip_rel": 0.7},
}


# ---------------------------------------------------------------------------
# 7. TRANSPARENCY: what changed after seeing data, and known limits
# ---------------------------------------------------------------------------
POST_HOC_DECISIONS = """
After the 3-subject trial:        added cal_rep (oracle) calibration, d_pearson, pred_std
                                   (cause: earliest-segment labels were outliers; noise 'improved' MAE via mean shift)
After the full Phase-1 output:    added MAE_centered / centered rule; fixed the headline rule (conservative);
                                   added the sampling extension (A2); wrote this document.
Not changed after seeing data:    all six grids, thresholds 0.5/1/2, bootstrap settings, 5 noise repetitions,
                                   earliest-segment primary calibration, cap of 50 queries.
"""

AMENDMENTS_V1_TO_V2 = """
 A1  Model: Schrumpf pretrained 7-s ResNet  ->  own PulseDB-ResNet18_1D trained on VitalDB (10-s, 1250 samples,
     PPG-only, 1 channel); the spec's 875-sample crop and author preprocessing no longer apply.
 A2  Sampling grid extended (positive control; frontier not reached at 25 Hz).
 A3  Protocol details made explicit: eligibility, context, ordering by T[0], query cap/selection, cal_rep.
 A4  Filter family fixed: first order.  Noise reference fixed: per subject.  Reference scaling convention fixed.
 A5  Metrics: added bias-free, Pearson and spread; decision rules and 'ALL' semantics fixed.
"""

KNOWN_LIMITS = """
 L1  One model, one dataset (VitalDB OR/ICU monitors, invasive-line labels); tolerances are model-specific.
 L2  Clean baseline is modest (beats constant BP by ~15 %); thresholds of 0.5-2 mmHg are small versus ~12.6 / 8.1 mmHg MAE.
 L3  The digital 0.5-8 Hz band-pass hides anything the AFE does outside that band; 'no effect' at high bandwidth /
     sampling rate is largely a property of the model's preprocessing, not of PPG.
 L4  Per-window min-max erases gain; relative clipping/quantisation are defined by a locked reference, not physics.
 L5  Single-window calibration injects that window's own degraded error into every query (calibrated dMAE >= calibration-free
     dMAE for noise, high-pass, clipping); cal_rep is an oracle.
 L6  Phase 1 is exploratory (see epistemic status); no multiplicity correction.
 L7  First-order analog model, white noise, one subject-level reference convention; sensitivity S1-S6 quantifies dependence.
"""

PHYSICAL_PHASE_CONTRACT = """
Unchanged in intent from v1.0: after the dimensionless requirement frontier is stable, measure a real sensor/AFE
(I_DC, I_PPG_rms/I_DC, noise PSD, H_AFE(f), headroom, TIA gain, ADC range) and map relative SNR, bandwidth,
relative quantisation and clipping to physical specifications; verify the representative AFE in LTspice.
"""

DATA = DataSpec()
MODEL = FrozenModelSpec()
PREPROC = PreprocessingSpec()
CALIBRATION = CalibrationSpec()
VIRTUAL_AFE = VirtualAFESpec()
METRICS = MetricSpec()
DECISIONS = DecisionRules()


def print_v2_summary() -> None:
    print("AFE/BP Study Specification v2.0")
    print("--------------------------------")
    print("Dataset :", DATA.dataset_name, f"({DATA.expected_n_subjects} subjects, {DATA.expected_n_segments} eligible segments)")
    print("Model   :", MODEL.architecture, "| 1 channel | frozen:", MODEL.weights_frozen)
    print("Primary calibration modes:", CALIBRATION.modes_primary, "| exploratory:", CALIBRATION.mode_exploratory)
    print("Headline rule:", DECISIONS.headline_rule)
    print("Experiments:")
    for name, status in EXPERIMENTS:
        print(f"  - {name:36s} {status}")


if __name__ == "__main__":
    print_v2_summary()
