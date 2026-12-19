# PPG AFE robustness

[![DOI 10.5281/zenodo.25406436](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25406436-19557e)](https://doi.org/10.5281/zenodo.25406436)

**[Ahmed Gdoura](https://orcid.org/0009-0001-3743-887X)** · [Study software v1.0.0](CHANGELOG.md) · Python engine v0.4.1

How much additional analog front-end (AFE) degradation can a frozen blood pressure estimator tolerate? This repository implements a virtual front end for photoplethysmography (PPG), two one-dimensional ResNet-18 estimators, and paired analyses of error and tracking.

The study evaluated 892 distinct VitalDB subjects. The primary comparison is the within-subject change in mean absolute error (ΔMAE) against clean input under the same calibration mode. The +1 mmHg preservation margin is specific to this experiment. It does not establish clinical accuracy or a hardware specification.

## Start with synthetic tests

Use the repository root for all commands. Python 3.12 is recommended. The CPU installation below targets Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
python -m pytest -q -m "not slow"
python -m pulsedb_afe.tools.check_spec_vs_config
```

The test suite includes generated waveforms, network architecture, cohort rules, analysis functions and plotting. Tests with external inputs skip when those inputs are absent. The specification check reports the documented legacy noise seed deviation. See [provenance](docs/provenance.md).

## Study design

| Stage | Subjects | Purpose | Implementation |
|---|---:|---|---|
| Phase 1 | 144 | Explore six axes on a 37-condition grid | [Sweep](pulsedb_afe/experiments/sweep.py) |
| Phase 2 | 458 new | Test 12 calibration-free hypotheses | [Analysis](p2exec/p2_analyze.py) |
| Stage 3B | 290 new | Test the ten calibrated C10 cells and the two second-order low-pass A cells as separate families | [Analysis](p3exec/p3_analyze.py) |
| Stage 3A | Phase 2 reused | Explore pairs and a six-step ladder with fixed windows | [Analysis](p3exec/p3a_analyze.py) |
| Stage 3A-R | Phase 2 reused | Restore the operating point after high-pass filtering and repeat the combination analysis | [Re-centring](p3exec/p3ar_execute.py) |

Phase 2 confirmed all 12 individual hypotheses. Stage 3B confirmed C10. In Family A, SBP was inconclusive and DBP met the criterion, so the family claim was unconfirmed. Combined degradation and its post-hoc frontier remain exploratory. Tracking and prediction spread can decline even when MAE meets the margin.

## Choose a workflow

- [Prepare external data and verify the frozen models](docs/data_access.md)
- [Train a reference estimator](docs/model_training.md)
- [Run Phase 1, reanalyse local predictions and draw the figures](docs/reproducibility.md)
- [Find the code behind each table and figure](docs/manuscript_mapping.md)
- [Review design and inference rules](docs/experimental_design.md)
- [Understand the historical checks and release edits](docs/provenance.md)

## Reproduction scope

The repository contains source code and configurations. It excludes recordings, participant lists, prediction tables, model binaries, manuscript files and private run histories. Reanalysis requires locally assembled predictions. Exact replay of the original Phase 2 and 3 access-controlled runs also requires the private protocols, records and original hash-pinned source. These dependencies are described in the linked guides.

The original study used the VitalDB component of PulseDB. See [PulseDB](https://doi.org/10.3389/fdgth.2022.1090854) and [VitalDB](https://doi.org/10.1038/s41597-022-01411-5) for the source data descriptions. Cite the software using [CITATION.cff](CITATION.cff). The [MIT license](LICENSE) applies to the repository software. External data and separately distributed models have their own terms.

## Citation

Gdoura, A. *PPG AFE robustness* (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25406436

The DOI identifies the study software release. The Python package retains its historical engine version. Check the Zenodo file list for availability of the original checkpoints. [Model verification instructions](docs/data_access.md#model-identity) include both expected hashes.

### Author affiliations

1. Department of Life Science Engineering, Technische Hochschule Mittelhessen University of Applied Sciences, Giessen, Germany
2. Department of Mathematics and Computer Science, Free University of Berlin, Berlin, Germany

## Development and AI-assisted tools

Ahmed Gdoura conceived and directed this research and developed the associated software.

OpenAI ChatGPT, Anthropic Claude, and Google Gemini were used as assistive tools for technical problem-solving, methodological discussions, implementation and debugging of selected software functions, visualization, and documentation.

The author specified the scientific requirements and algorithms, executed the experiments, independently reviewed the implementation and numerical results, and made the final methodological and interpretive decisions. The author assumes responsibility for the software and reported findings.
