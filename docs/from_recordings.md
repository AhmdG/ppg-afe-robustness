# From PulseDB recordings to figures

Use Python 3.12 on Linux from the repository root after following the [installation instructions](../README.md). The commands use CPU inference with two frozen checkpoints. Obtain inputs independently and work outside Git. No historical predictions, aggregate tables or run manifests are inputs to the recording workflow.

## What readers can reproduce

Phase 1 can run independently from the specified PulseDB files and checkpoints. Figures 1–4 and S1 also require the original later candidate pool after pilot exclusions. The five exclusions were recorded before allocation. The initial pilot selection method has not been recovered. The public dataset alone does not establish those choices. This repository distributes neither the pilot IDs nor the candidate pool. Without that local input, the exact later cohorts cannot currently be regenerated from this repository alone. Do not substitute arbitrary exclusions or claim exact replay of the original controlled runs.

## Start with generated signals

Run `python -m scripts.reproduce synthetic`. This uses a synthetic recording and dummy predictors to check condition counts, row counts and shared predictions. It requires no medical records or model files.

## Prepare a private directory

See [sources and model hashes](data_access.md) for PulseDB, VitalDB and checkpoint details. Use the VitalDB component of PulseDB v2. The individual recordings contain the raw signal and neighbouring context. The subset matrices alone are insufficient.

Set `D` to a directory containing these inputs and `O` to a separate private working area. The example assumes both directories are outside the checkout.

```bash
D="$HOME/pulsedb-input"
O="$HOME/ppg-work"
mkdir -p "$O"
python pulsedb_v2_make_file_list_FAST.py "$D/VitalDB_CalFree_Test_Info.mat" --output-dir "$O/checklist"
```

- Place `VitalDB_CalFree_Test_Info.mat`, `VitalDB_CalFree_Test_Subset.mat` and `VitalDB_Train_Subset.mat` in D. The training file supplies the subject field for overlap checks.
- Use the checklist to obtain the 144 individual MAT files in `$D/PulseDB_Vital_selected`. Preserve the original basenames. Use independent regular copies.
- Place `pulsedb_ppgonly_resnet18_sbp.pt` and `pulsedb_ppgonly_resnet18_dbp.pt` in `$D/pulsedb_outputs`. The loader checks both hashes before inference.
- Use `--first`, `--later` or `--models` to override the corresponding directories. Treat the output tree as private. It contains intermediate records, filenames, a link to the input recordings and local predictions. Choose a new output directory for each run. There is no automatic resume.

## Phase 1 and Figure S-A1

```bash
python -m scripts.reproduce smoke --data "$D" --out "$O/smoke"
python -m scripts.reproduce phase1 --data "$D" --out "$O/phase1"
```

The smoke check processes two recordings. The full command rebuilds the selection, validates label alignment, checks training overlap and reconstructs context for 43,733 eligible segments. It runs the 37-condition sweep and generates figSA1 in PDF and PNG. The intermediate e0_predictions.csv supplies true labels to the historical sweep interface. It contains no predicted labels and cannot serve as an independent E0 regression reference. The separate [legacy guide](reproducibility.md) covers that check.

## Later figures

Use only authorized copies. The default candidate directory is `$D/PulseDB_Vital_phase2_candidates_1385`. Provide one of the following local text files, with one original subject stem per line.

- `--pool` accepts the 1,380 candidate stems after removal of the five pilots, in any order. The directory needs only the recordings actually assessed.
- `--pilots` accepts the original frozen five-line file with all 1,385 candidate filenames present. Its exact bytes are verified.

The reader workflow verifies the allocation orders before screening. It limits access to the first 796 Phase 2 and 538 Stage 3B positions and checks both selected cohort digests before inference. The four unassessed Phase 2 positions and the final 42 Stage 3B positions are excluded. The stopping limits implement the historical design for reconstruction. This is not a prospective screening study.

```bash
python -m scripts.reproduce later --data "$D" --pool "$D/pool.txt" --out "$O/later"
```

This command computes the Figure 1 counts from screening outcomes, Figure 2 from Phase 2, Figures 3 and S1 from Stage 3B, and Figure 4 from Stage 3A-R. Optional `--include-3a` runs the historical fixed-window arm for supplementary analysis. Missing predictions for failed windows remain missing. Stage 3A-R restores the operating point after high-pass filtering.

To run both parts together, use the following command instead of the two full commands above.

```bash
python -m scripts.reproduce all --data "$D" --pool "$D/pool.txt" --out "$O/all"
```

## Redraw without inference

```bash
python -m scripts.reproduce redraw --phase1-results "$O/phase1" --later-results "$O/later" --out "$O/redrawn"
```

For a combined run pass "$O/all" to both results options. The redraw reads flow.json and four local aggregate CSVs. The older scripts.paper_figures command uses transcribed flow counts and is retained for compatibility.

## Evidence and limits

The author's local Phase 1 reconstruction matched the archived finite SBP and DBP predictions exactly across 486,720 rows. Summary differences were below 4 × 10⁻¹⁵ mmHg for the four metrics checked. Separate later-stage checks used two Phase 2 participants again in 3A and 3A-R and two other participants in 3B. All finite predictions matched exactly. For each target in 3A, 3,186 of 14,872 entries were missing at the same positions in both versions. All 14,872 entries per target in the 3A-R sample were finite. These are sample counts. The checks exercised the underlying workflow during development. A complete later-cohort rerun of this packaged command has not been performed.
