# bot-or-not-mcgill

English-first competition hardening for the McGill Bot or Not challenge.

The current codebase focuses on a practical phase-2 workflow:

- load the shipped `dataset.posts&users.*.json` schema and optional `dataset.bots.*.txt` labels
- auto-select the strongest supported English model by cross-validated competition utility
- evaluate a saved model bundle on labeled practice data
- generate `[team_name].detections.[lang].txt` submission files for unlabeled datasets
- orchestrate practice and final competition runs into timestamped run directories

## Scope

Phase 2 remains intentionally narrow:

- English is the only supported training target for model tuning
- French parsing works, but French-specific training and thresholds are phase 2
- the train CLI now defaults to `--model-type auto`, which compares the built-in `logistic` and `histgb` tracks and persists only the winning artifact
- on the current English practice dataset, `histgb` is the strongest baseline, so the docs no longer treat logistic as the primary path

## Data Schema

The implementation treats the provided practice files as the source of truth.

Expected dataset shape:

- top-level JSON object with keys: `id`, `lang`, `metadata`, `posts`, `users`
- `posts` entries with: `text`, `created_at`, `id`, `author_id`, `lang`
- `users` entries with: `id`, `tweet_count`, `z_score`, `username`, `name`, `description`, `location`

Expected label shape:

- one user id per line, matching the practice `dataset.bots.*.txt` files

## Features

Dense account features include:

- `tweet_count` and `z_score`
- profile-field lengths and empty-field flags
- mean and standard deviation of post character and token lengths
- per-post URL, hashtag, and mention rates
- duplicate-post ratio and unique-post ratio
- inter-post timing statistics
- posting-hour entropy

## Setup

Create a local virtual environment and install the pinned dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
```

## CLI

Train an English model bundle from the practice dataset:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json data/dataset.posts\&users.30.json \
  --labels data/dataset.bots.30.txt \
  --lang en \
  --model-out models/english-best.joblib
```

This defaults to `--model-type auto`. To force a single candidate, add `--model-type logistic` or `--model-type histgb`.

Evaluate a saved model on labeled data:

```bash
.venv/bin/python -m bot_or_not.evaluate \
  --dataset-json data/dataset.posts\&users.30.json \
  --labels data/dataset.bots.30.txt \
  --model models/english-best.joblib
```

Generate a submission file:

```bash
.venv/bin/python -m bot_or_not.predict \
  --dataset-json data/dataset.posts\&users.30.json \
  --model models/english-best.joblib \
  --team-name my-team \
  --output my-team.detections.en.txt
```

If `--output` is omitted, prediction defaults to `[team_name].detections.[lang].txt`.

## Orchestration

Create a full practice run directory with auto-selection, reports, and an optional detections file:

```bash
.venv/bin/python -m bot_or_not.compete practice \
  --dataset-json data/dataset.posts\&users.30.json \
  --labels data/dataset.bots.30.txt \
  --lang en \
  --run-dir runs \
  --team-name my-team
```

Score an unlabeled dataset with an existing saved model bundle and create a final run directory:

```bash
.venv/bin/python -m bot_or_not.compete final \
  --dataset-json data/dataset.posts\&users.30.json \
  --model models/english-best.joblib \
  --team-name my-team \
  --run-dir runs
```

Each run directory is created under `runs/<timestamp>-en-<slug>/` and contains:

- `best-model.joblib`
- `selection-report.json`
- `evaluation-report.json` for `practice`
- `prediction-report.json` for `final`
- `[team_name].detections.en.txt` when prediction output is requested

## Testing

Run the test suite with:

```bash
.venv/bin/python -m pytest
```

The smoke tests cover auto-selection, the low-level train/evaluate/predict flow, and the higher-level `compete practice` / `compete final` orchestration commands on the real English practice dataset.
