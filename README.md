# CAN bus intrusion detection

An offline, reproducible binary-classification study for the HCRL Car-Hacking recordings. The code builds on the supplied validator and supports validation, chronological experiments, footprint comparisons, held-out-recording experiments, and presentation figures. It does not include the dataset or claim any results.

## Setup

From this project folder, create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip freeze > requirements-lock.txt
```

Use the folder containing `DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, and `RPM_dataset.csv` as the data directory. For example, with your current layout:

```bash
DATA_DIR='/Users/sumitkumar/Downloads/Lectures/Fall 2026/ML/Project/can_ids_project/data/raw/'
python src/01_validate_data.py --data-dir "data/raw"
```

Examine `results/validation.csv` before continuing. The loader stops on invalid records or out-of-order timestamps; diagnose those instead of silently changing them. Recording name identifies the attack scenario, but each file contains both normal and attack frames.

```bash
# Quick smoke run (small sample, two models; not final results)
python src/02_experiments.py --data-dir "data/raw" --cap 2000 --trials 1 --models majority tree
# Full study (may take considerable time and memory)
python src/02_experiments.py --data-dir "data/raw" --cap 30000 --trials 3
python src/03_report.py
python -m unittest discover -s tests -v
```

Each run overwrites identically named outputs; use a separate `--output-dir` for each run. Models are serialized with joblib; only load files you trust. `requirements-lock.txt` captures the exact environment used for a run; the supplied ranges alone are not a lockfile.

## Method

Each entire file is read in original order. Within each recording the first 60%, next 20%, and final 20% of rows form train, validation, and test. Timing features are computed causally across split boundaries before sampling. First occurrences use zero. A fixed-seed reservoir sample of up to `--cap` rows is taken independently from each segment of each recording. This bounds memory, but results describe sampled test frames and pooled metrics weight recordings by their sampled sizes, not necessarily their original traffic proportions. See the manifest for full and sampled class counts. Sampling can miss rare classes; increase the cap if the loader reports this. No normal-run-only file is included in this protocol.

Model settings are sampled from the ranges in `src/02_experiments.py` and selected by F1 on the chronological validation segment, one candidate evaluation per model. This is a chronological holdout, not multi-fold cross-validation. All models use the same frames. Scaling is fit inside each pipeline. Each selected model is refit on sampled training and validation frames, and scored on sampled test frames. Default classifier decision thresholds are used. `tuning.json` records the candidates and chosen values. Keep the test untouched during development; rerunning after changing decisions based on test results requires a new independent test for an unbiased final estimate.

The separate robustness table fits default, untuned models on the training portions of three recordings and scores the test portion of the fourth. It holds out both an attack and its recording conditions, so it does not isolate attack novelty. Gear and RPM are separate spoofing recordings; do not equate four files with four independent attack families without explanation.

## Outputs and interpretation

- `validation.csv`: class counts, invalid fields, ordering warnings and timestamp coverage.
- `split_manifest.csv`: per-recording row boundaries and full/sample class counts (row positions are zero-based, end exclusive).
- `tuning.json`, `run_metadata.json`: selection and environment information.
- `model_comparison.csv`, `per_recording.csv`: precision, recall, F1, average precision, confusion counts and false-positive rate. Average precision for the hard-decision rule is based on binary scores.
- `unseen_recording.csv`: held-out-recording metrics; settings are defaults, not main-experiment tuned settings.
- `feature_importance.csv`: tree/forest impurity importances; these can be biased and do not prove causality.
- `.joblib` models and PNG figures.