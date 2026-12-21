# Manuscript map

| Item | Implementation or input | Interpretation |
|---|---|---|
| Table I | p2plan/p2_plan.py and p3exec/afe_bp_specification_v3_0.py | Family membership and descriptive cells |
| Table II | pulsedb_afe/config/study.yaml | Original grids, excluding E2b |
| Table III | Stage summary_macro.csv, clean rows by mode | Subject-macro MAE |
| Figure 1 | scripts/reproduce.py | Screening decisions and allocation counts. The legacy scripts/paper_figures.py uses transcribed totals. |
| Figure 2 | p2exec/p2_analyze.py → hypotheses.csv | Calibration-free intervals |
| Figure 3 | p3exec/p3_analyze.py → hypotheses.csv | Ten C cells and two A cells |
| Figure 4 | p3exec/p3ar_analyze.py → ladder.csv | Corrected exploratory arm |
| S-A and Figure S-A1 | sweep, summarize, p2plan and p3_power_sim_v0_2.py | Exploratory grid and planning |
| S-B | study_v2_e2b_sampling.yaml | Sampling extension |
| S-C | experiments/sensitivity.py and p2exec/p2_sensitivity.py | Alternate definitions |
| S-D and Figure S1 | analysis/metrics.py, p2_reporting.py and p3_reporting.py | Tracking and spread, C10 correlation changes |
| S-E | p3a_analyze.py, p3ar_analyze.py and p4exec/p4_powersim.py | Pairs, ladder and planning |
| S-F | p3a_diag.py and p3ar_analyze.py | Artefact diagnosis and correction |
| S-G | docs/source-changes.tsv and private archival records | File identity and historical evidence |

Cross-check the Phase 2 upper bound for DBP added SNR 10 dB (+0.909 mmHg), A1 upper bound (+1.025), and corrected calibration-free step 6 means (+0.949 SBP and +1.047 DBP). These are manuscript targets for local validation.
