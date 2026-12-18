# Provenance and access limits

The authors report signing and hash-locking the confirmatory protocols locally in advance. No externally timestamped registration was supplied. File digests check byte identity. They cannot date a decision or validate the numerical results. The historical Phase 1 main sweep lacks a run manifest, and the E2b code version is unresolved. The legacy noise seed masks the high bit of the CRC32 value. The configuration preserves this choice to keep paired analyses consistent.

The local audit reported matches for all 45 distinct S-G digests checked. It omitted the original selected cohort list and predictions CSV. The two model fingerprints are in config/reference.yaml. No original data or signed run records are distributed here.

## Release edits

[Source changes](source-changes.tsv) compares candidate source bytes against the review export. The public copy removes pilot defaults, case examples and machine paths. The two Phase 2 screening modules pin the public versions of p2_rules.py and p2_case_label_check.py. Original historical hashes remain in the comparison table.

Editing a comment in afe/quantization.py and a local path in specification v3.0 changes their file digests. The original execution checks in p2exec and p3exec deliberately retain their historical pins. The public files cannot satisfy every historical pin. For historical verification use the unchanged private sources, original protocols and original records. Keep any independent calculation separate.

The earlier 20 Hz Experiment 1 is outside the merged study's independent confirmatory claims. Its missing configuration, dependent audit tools and tests were omitted. Historical execution wrappers refer to private paths and exact run histories. Machine-bound Phase 3 test harnesses were replaced in scope by portable synthetic analysis and re-centring tests. The training implementation uses restricted checkpoint loading. The package version identifies the underlying 0.4.1 engine. The release tree contains documented edits.

## Archive preparation

Verify checkpoint fields, training metadata, rights and authorship before distribution. The following creates a new local staging folder for the two original files and their checksums. No upload is performed.

```bash
python -m scripts.checkpoints "$PULSEDB_DIR/pulsedb_outputs" --inspect --stage "$PULSEDB_DIR/zenodo-review"
```

The training code can include optimizer state, configuration and history in each file. Review these locally. If publishing a weights-only derivative, assign new hashes and distinguish it from the frozen files. For a versioned deposit, archive the reviewed Git tag alongside the verified files, identify the software and model terms separately, and cite the assigned version DOI. Never include the parent data directory.
