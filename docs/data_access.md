# External inputs

Obtain the PulseDB v2 VitalDB-derived source recordings and matching subset metadata from an authorized source. Record the source URL, version and file checksums locally. The authors used Kaggle. A specific Kaggle mirror and snapshot have not been independently established. The original source recordings for later phases include candidates outside the standard subset files.

Use a separate private working directory. Commands below assume an empty working area that contains the indicated inputs. Avoid writing into an archived experiment.

```bash
export PULSEDB_DIR=/absolute/path/to/private-working-copy
D="$PULSEDB_DIR"
python pulsedb_v2_make_file_list_FAST.py "$D/VitalDB_CalFree_Test_Info.mat" \
  --output-dir "$D/checklist" --segments-dir "$D/PulseDB_Vital_selected"
```

Check the generated file list against the local recording directory. Supply the individual source MAT files there. Resolve missing files before the context audit.

```bash
python PulseDB_v2_context_audit.py --segments-dir "$D/PulseDB_Vital_selected" \
  --selection-csv "$D/checklist/selected_segments.csv" --verify-all \
  --out-dir "$D/PulseDB_v2_context_audit_full"
python -m scripts.checkpoints "$D/pulsedb_outputs" --inspect
```

The sweep reads context_eligibility_manifest.csv and context_reconstruction_check.csv. The clean reference regression additionally reads pulsedb_outputs/e0_predictions.csv from the original frozen-model evaluation. The regression targets all 43,733 eligible segments. The manuscript's subject-macro clean estimates use selected queries and differ from those regression targets.

## Model identity

Place both original files in pulsedb_outputs. The verification utility checks both digests before optional restricted loading.

| Filename | SHA-256 |
|---|---|
| pulsedb_ppgonly_resnet18_sbp.pt | 2b047a8527f393cd2d694fe5dc8d7e7605f1cfc5e04a791b8fdddd4ba90ae37b |
| pulsedb_ppgonly_resnet18_dbp.pt | 088b68e3fa0ed0cdd8f0ccaa0df4c09cc5881f6c9e34b5c6ab007bec28cbe520 |

## Later phases

The five pilot exclusions, deterministic allocation, screening order, cohort lists and signed completion records stay private. For adapted planning and screening code set PPG_PILOTS_FILE to a private file with one pilot ID per line in protocol order before starting Python. The original protocol hash checks still apply. The private file alone cannot recreate a frozen run. The later cohort lineage checks covered training, CalFree, AAMI-Cal and AAMI-Test. The CalBased subset could not be checked directly.
