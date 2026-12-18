# Study design and interpretation

The simulator operates on the raw chained signal. Low-pass and high-pass filtering precede additive noise, acquisition-rate changes, relative quantization and clipping. A fixed Chebyshev type-II band-pass and per-window min–max normalization precede inference. Relative levels depend on clean subject-level references. They cannot be read as absolute hardware requirements.

Phase 1 selected individual hypotheses. The E2b extension was exploratory and separate. Phase 2 independently tested calibration-free preservation. Stage 3B independently tested two prespecified families. The A family evaluated a second-order low-pass at 6 Hz. C10 evaluated milder one-point calibration conditions. Each family requires all its cells to pass. The two descriptive calibrated SBP conditions and second-order high-pass conditions are outside those claims.

The primary statistic averages within participant before taking the cohort mean. Bootstrap resampling pairs clean and degraded measurements. An upper 95% bound below +1 mmHg supports preservation. A lower bound at or above the margin supports evidence against preservation. Other intervals are inconclusive. The representative calibration is an exploratory oracle. Inspect correlation, bias, centred error and prediction spread alongside MAE.

Stage 3A exposed an operating-point artefact after high-pass filtering. The separate 3A-R simulation restores the clean mean before applying the fixed quantizer and clipping windows. The resulting ladder and post-hoc frontier reuse Phase 2 participants. The Phase 4 planning code does not establish independent confirmation. S1 through S5 were rerun. S6 was an eligibility identity check, with no separate inference run.
