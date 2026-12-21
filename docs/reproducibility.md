# Component and legacy workflows

For the integrated workflow, see [From PulseDB recordings to figures](from_recordings.md).

Run commands from a checkout. The wheel contains the core package. The checkout also supplies the stage scripts and tests. Follow [external inputs](data_access.md) first. Use fresh output directories outside Git.

## Phase 1 and E2b

```bash
export CUDA_VISIBLE_DEVICES=""
D="${PULSEDB_DIR:?set PULSEDB_DIR}"
O=$(mktemp -d "$D/reanalysis.XXXXXXXX")
python -m scripts.checkpoints "$D/pulsedb_outputs"
python -m pulsedb_afe.experiments.sweep --data-dir "$D" --max-subjects 3 --out-dir "$O/smoke"
python -m pulsedb_afe.experiments.sweep --data-dir "$D" --out-dir "$O/sweep"
python -m pulsedb_afe.analysis.summarize --run-dir "$O/sweep"
study=pulsedb_afe/config/study_v2_e2b_sampling.yaml
python -m pulsedb_afe.experiments.sweep --data-dir "$D" --study "$study" --only fs_hz --out-dir "$O/e2b"
python -m pulsedb_afe.analysis.summarize --study "$study" --run-dir "$O/e2b"
```

With the original E0 evaluation CSV available, also run the reference check. The sensitivity commands subcommand prints a plan for review.

```bash
python -m pulsedb_afe.experiments.reference_validation --data-dir "$D" --out-dir "$O/reference"
python -m pulsedb_afe.experiments.sensitivity commands --data-dir "$D" --runs-root "$O" --main-run "$O/sweep"
```

## Independent reanalysis of local predictions

For each stage supply the matching assembled folder containing predictions.csv. The four input shell variables below refer to separate folders. The script checks cohort size and condition coverage. It computes aggregate tables using the study analysis functions, with 2,000 bootstrap draws and seed 20261014. It reconstructs the joint readout from the study grids. It does not certify cohort identity, check all windows, verify signatures or create a historical run record.

```bash
python -m scripts.reanalyze p2 "$P2_ASSEMBLED" "$O/p2"
python -m scripts.reanalyze 3b "$P3_ASSEMBLED" "$O/3b"
python -m scripts.reanalyze 3a "$P3A_ASSEMBLED" "$O/3a"
python -m scripts.reanalyze 3ar "$P3AR_ASSEMBLED" "$O/3ar"
```

The independent path produces separate summaries, hypothesis or combination tables. The historical comparison of 3A-R against 3A also requires original failure and per-subject tables. The original command-line runners enforce additional private gates. Do not edit frozen records to force a pass.

## Figures

To regenerate the six figures from the author's archived runs layout, use a fresh destination.

```bash
python -m scripts.paper_figures "$RUNS" "$O/figures"
```

The wrapper uses the counts and exclusion reasons from manuscript Figure 1. The separate --flow option draws a simplified diagram from eight totals. It expects exactly one hypotheses.csv under each of p2_execution and p3_analysis and one ladder.csv under p3ar_analysis. Select specific files explicitly when multiple runs exist.

```bash
python -m scripts.figures --p1 "$O/sweep/summary_macro.csv" \
  --p2 "$O/p2/hypotheses.csv" --p3 "$O/3b/hypotheses.csv" \
  --ladder "$O/3ar/ladder.csv" --flow 800 458 338 4 580 290 248 42 \
  --out "$O/recalculated-figures"
```

The plotting implementation is a reconstruction. Check labels, intervals and values against the manuscript before use. The plots use signed changes in correlation. PNG and PDF versions share the same underlying values.

## Local validation

The default suite covers the package, planning modules and release tools. Run the independent screening tests in a separate process.

```bash
python -m pytest -q p2screen/tests/test_p2_screen.py -k "window_eligibility or includeflag or d12 or identity_rules or format_and_file or field_guard or code_pins"
```

Optional inputs include PULSEDB_SAMPLE_MAT for single-recording checks, PULSEDB_DIR for model regression and P2_INPUTS for planning. Full historical screening and execution tests depend on private protocol templates and original source pins. Never provide original identifiers to synthetic fixtures.

## Compare selected manuscript values

Run `python -m scripts.check_paper "$RUNS"` to check 12 reported quantities from existing aggregate files at manuscript precision. A discrepancy produces a nonzero exit code. This check is independent of figure rendering and does not rerun inference. Optionally add `--training-zip /path/to/pulsedb_outputs.zip`. The archive inspection hashes the two models before reading the training configuration. It does not extract files or deserialize tensors.
