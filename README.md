# bot-or-not-mcgill

Bilingual competition hardening for the McGill Bot or Not challenge.

The current codebase focuses on a practical phase-3 workflow:

- load the shipped `dataset.posts&users.*.json` schema and optional `dataset.bots.*.txt` labels
- auto-select the strongest supported English or French model by cross-validated competition utility
- evaluate a saved model bundle on labeled practice data
- generate `[team_name].detections.[lang].txt` submission files for unlabeled datasets
- orchestrate English-only, French-only, or bilingual practice/final runs into timestamped run directories

## Data Layout

The repository now separates competition-provided and self-collected data:

- `data/official/english/`
- `data/official/french/`
- `data/self_collected/english/`
- `data/self_collected/french/`

The shipped competition practice files live under `data/official/...`. The `self_collected` directories are reserved for additional training data you add later.

The repository now includes a concrete English auxiliary-source pattern for `pan19-en`:

- normalize the official PAN 2019 English training archive into the competition-style schema with `python -m bot_or_not.normalize_pan19`
- reference the normalized output from `data/self_collected/english/aux-manifest.pan19-en.json`

The checked-in `twibot20-en` directory remains only as an unlabeled raw-sample reference because the public TwiBot-20 sample omits labels.

## Scope

Phase 3 remains intentionally narrow:

- English and French are both supported as separate training targets
- the system still uses separate per-language models and thresholds rather than multilingual joint training
- the train CLI now defaults to `--model-type auto`, which compares the built-in `logistic`, `hybridtext`, `histgb`, `extratrees`, and `ensemble` tracks and persists only the winning artifact
- model selection now reserves a fixed stratified holdout split on the primary labeled dataset; cross-validation and threshold selection run on the remaining primary accounts, then the winning setup is reported once on that holdout before the saved model is refit on the full primary dataset
- the bilingual wrapper is orchestration-only: it runs English and French side by side and aggregates artifacts in one run directory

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
- richer tree-only behavioral features such as username digit patterns, vocabulary diversity, punctuation and casing ratios, retweet share, weekday entropy, and burst-vs-gap timing rates

Model tracks currently include:

- `logistic`: char-level TF-IDF over posts plus base dense account features
- `hybridtext`: account-level word and char TF-IDF timeline embeddings projected with SVD, combined with extended dense account features in a calibrated linear classifier
- `histgb`: calibrated histogram gradient boosting over base dense account features
- `extratrees`: calibrated ExtraTrees over the extended dense feature set
- `ensemble`: a probability blend of `histgb` and `extratrees` with cross-validated component weights

## Setup

Python 3.11 is the supported baseline for this repository. Python 3.10 and older are out of scope for the checked-in lockfile and CI workflow.

Create a local virtual environment and install the pinned dependencies:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock
```

On Windows with the `py` launcher:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.lock
```

## Maintaining The Lockfile

`pyproject.toml` is the dependency source of truth. `requirements.lock` is compiled from it with `pip-tools`.

Install the maintainer tooling:

```bash
python3.11 -m pip install "pip-tools>=7.5,<8"
```

Regenerate the lockfile from `pyproject.toml` plus the `dev` extra:

```bash
python3.11 -m piptools compile pyproject.toml --extra dev --strip-extras --output-file requirements.lock
```

## CLI

Train an English model bundle from the practice dataset:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --labels data/official/english/dataset.bots.30.txt \
  --lang en \
  --model-out models/english-best.joblib
```

Train a French model bundle from the practice dataset:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json data/official/french/dataset.posts\&users.31.json \
  --labels data/official/french/dataset.bots.31.txt \
  --lang fr \
  --model-out models/french-best.joblib
```

Both default to `--model-type auto`. To force a single candidate, add `--model-type logistic`, `--model-type hybridtext`, `--model-type histgb`, `--model-type extratrees`, or `--model-type ensemble`.

To augment English training with one or more normalized self-collected sources, add `--aux-manifest`:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --labels data/official/english/dataset.bots.30.txt \
  --lang en \
  --model-out models/english-best.joblib \
  --aux-manifest data/self_collected/english/aux-manifest.pan19-en.json
```

Auxiliary sources are used only for fit-time augmentation. Cross-validation, threshold selection, and the reported holdout metric remain anchored to the primary official dataset.

For source-aware mixed-source training, the English train and single-language practice flows now also support:

- `--aux-weight <float>` to retain only a deterministic fraction of each auxiliary source during fit-time augmentation
- `--aux-common-features-only` to disable profile- and timing-derived dense features during mixed-source training

Example conservative mixed-source run:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --labels data/official/english/dataset.bots.30.txt \
  --lang en \
  --model-out models/english-best.joblib \
  --aux-manifest data/self_collected/english/aux-manifest.pan19-en.json \
  --aux-weight 0.5 \
  --aux-common-features-only
```

Evaluate a saved model on labeled data:

```bash
.venv/bin/python -m bot_or_not.evaluate \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --labels data/official/english/dataset.bots.30.txt \
  --model models/english-best.joblib
```

```bash
.venv/bin/python -m bot_or_not.evaluate \
  --dataset-json data/official/french/dataset.posts\&users.31.json \
  --labels data/official/french/dataset.bots.31.txt \
  --model models/french-best.joblib
```

When you evaluate a saved model on the same labeled practice dataset used during training, the output now marks that result as a `primary_dataset_refit` score and includes the stored `selected_holdout` summary for a less optimistic reference point.

Generate a submission file:

```bash
.venv/bin/python -m bot_or_not.predict \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --model models/english-best.joblib \
  --team-name my-team \
  --output my-team.detections.en.txt
```

If `--output` is omitted, prediction defaults to `[team_name].detections.[lang].txt`.

```bash
.venv/bin/python -m bot_or_not.predict \
  --dataset-json data/official/french/dataset.posts\&users.31.json \
  --model models/french-best.joblib \
  --team-name my-team \
  --output my-team.detections.fr.txt
```

## Orchestration

Create a full single-language practice run directory with auto-selection, reports, and an optional detections file:

```bash
.venv/bin/python -m bot_or_not.compete practice \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --labels data/official/english/dataset.bots.30.txt \
  --lang en \
  --run-dir runs \
  --team-name my-team
```

The same command works for French by changing `--dataset-json`, `--labels`, and `--lang fr`.

Single-language English practice runs also accept `--aux-manifest`, `--aux-weight`, and `--aux-common-features-only` with the same semantics as `train`. Bilingual practice intentionally leaves auxiliary manifests and auxiliary policy flags out of scope for this first integration.

Run a bilingual practice workflow in one top-level command:

```bash
.venv/bin/python -m bot_or_not.compete practice \
  --lang both \
  --dataset-json-en data/official/english/dataset.posts\&users.30.json \
  --labels-en data/official/english/dataset.bots.30.txt \
  --dataset-json-fr data/official/french/dataset.posts\&users.31.json \
  --labels-fr data/official/french/dataset.bots.31.txt \
  --team-name my-team \
  --run-dir runs
```

Score an unlabeled dataset with an existing saved model bundle and create a final run directory:

```bash
.venv/bin/python -m bot_or_not.compete final \
  --lang en \
  --dataset-json data/official/english/dataset.posts\&users.30.json \
  --model models/english-best.joblib \
  --team-name my-team \
  --run-dir runs
```

## Windows Batch Helper

On Windows, the repository now includes `run_windows_workflows.bat`, which wraps the main commands behind one entry point:

```powershell
.\run_windows_workflows.bat help
.\run_windows_workflows.bat train-en-aux
.\run_windows_workflows.bat practice-en-aux my-team
.\run_windows_workflows.bat train-both
```

The batch file uses the checked-in practice datasets, writes models to `models\`, writes run folders to `runs\`, and defaults the English auxiliary source to `data\self_collected\english\aux-manifest.pan19-en.json`. Final-scoring actions are included too, but you must first update the placeholder unlabeled dataset paths near the top of the batch file.

By default, the CLI now emits human-readable status logs and progress bars to `stderr` while keeping the machine-readable JSON result on `stdout`. To silence that extra output for automation, set `BOT_OR_NOT_VERBOSE=0` before invoking the commands.

Bilingual final workflow:

```bash
.venv/bin/python -m bot_or_not.compete final \
  --lang both \
  --dataset-json-en data/official/english/dataset.posts\&users.30.json \
  --model-en models/english-best.joblib \
  --dataset-json-fr data/official/french/dataset.posts\&users.31.json \
  --model-fr models/french-best.joblib \
  --team-name my-team \
  --run-dir runs
```

Single-language run directories are created under `runs/<timestamp>-en-<slug>/` or `runs/<timestamp>-fr-<slug>/` and contain:

- `best-model.joblib`
- `selection-report.json`
- `evaluation-report.json` for `practice`, with both the stored primary holdout summary and a separate refit-on-practice score
- `prediction-report.json` for `final`
- `[team_name].detections.en.txt` when prediction output is requested

Bilingual run directories are created under `runs/<timestamp>-both-<slug>/` and contain:

- `summary.json`
- `en/` with English artifacts
- `fr/` with French artifacts

## Testing

Run the test suite with:

```bash
.venv/bin/python -m pytest
```

The smoke tests cover English, French, and bilingual auto-selection plus the low-level and orchestration workflows on the real practice datasets. CI runs the core unit tests plus the English end-to-end smoke path on Python 3.11.
