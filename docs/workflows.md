# Competition workflows

Complete the [root setup](../README.md#quick-start) first and run from the
repository root. Examples use the macOS/Linux virtual-environment interpreter;
on Windows use `.\.venv\Scripts\python` and PowerShell syntax instead.

These commands execute real local training or scoring and write artifacts.
Only load trusted `.joblib` bundles: joblib deserialization can execute code.
The [GUI mock runner](development.md#localhost-gui) is the non-training preview.

## Official-first optimize

Use disjoint official and practice datasets for this workflow. With the shipped
datasets, exact practice timelines appear in official shards, so optimize stops
before training. Use the offline split audit below to inspect the overlap.

```bash
.venv/bin/python -m bot_or_not.compete optimize \
  --lang both --data-root data --run-dir runs
```

Use `--lang en` or `--lang fr` for one language. Optimize discovers all labeled
official shards and exactly one labeled practice dataset per language using the
[data layout](../data/README.md). It trains on official data, uses grouped
validation for the shipped English IDs `1, 3, 5` and French IDs `2, 4, 6`, and
scores practice separately. If those exact groups are unavailable it falls back
to stratified selection (`--folds` defaults to 3). See
[evaluation policy](model-design.md#validation-and-evaluation) before interpreting
the reports.

### Audit the splits without training

```bash
.venv/bin/python -m bot_or_not.split_audit --data-root data --lang both
```

The command prints aggregate counts, repository-relative paths, and input file
checksums. Use `--output PATH` to also save the JSON. See the
[evaluation evidence](evaluation-evidence.md) for the exact match definitions and
the [audit report for the shipped data](split-audit-current.json).

### Optional PAN sweep

First generate the local normalized JSON using the [PAN guide](../data/self_collected/english/pan19-en/README.md).
Then add `--pan-sweep` to an English or bilingual optimize command:

```bash
.venv/bin/python -m bot_or_not.compete optimize \
  --lang en --data-root data --run-dir runs --pan-sweep
```

This compares an official-only baseline with auxiliary fractions `0.1`, `0.25`
and `0.5`, all with common-features-only semantics. A PAN trial is promoted only
if practice utility improves, practice false positives do not increase, and
official validation utility does not decrease. Practice therefore participates
in sweep selection; it is not an untouched test set for that experiment.

The default manifest is `data/self_collected/english/aux-manifest.pan19-en.json`;
override it with `--pan-manifest PATH` only alongside `--pan-sweep`.
Missing normalized PAN files cause an error rather than a silent skip.
The sweep applies only to English in a bilingual run.

## Practice orchestration

Practice mode trains on practice data, unlike official-first optimize:

```bash
.venv/bin/python -m bot_or_not.compete practice \
  --dataset-json 'data/practice/english/dataset.posts&users.30.json' \
  --labels data/practice/english/dataset.bots.30.txt \
  --lang en --run-dir runs --team-name my-team
```

Omit `--team-name` to skip the detections file. For French use the French paths
below and `--lang fr`. Practice defaults to five folds.

Bilingual practice requires explicit inputs:

```bash
.venv/bin/python -m bot_or_not.compete practice \
  --lang both \
  --dataset-json-en 'data/practice/english/dataset.posts&users.30.json' \
  --labels-en data/practice/english/dataset.bots.30.txt \
  --dataset-json-fr 'data/practice/french/dataset.posts&users.31.json' \
  --labels-fr data/practice/french/dataset.bots.31.txt \
  --team-name my-team --run-dir runs
```

Single-language practice accepts same-language auxiliary manifests and the policy
flags described below; shipped auxiliary recipes cover English. Bilingual practice
rejects auxiliary manifests and auxiliary policy flags.

## Manual train, evaluate and predict

The low-level commands accept explicit paths without requiring the discovery
layout. Train a primary-only English bundle:

```bash
.venv/bin/python -m bot_or_not.train \
  --dataset-json 'data/practice/english/dataset.posts&users.30.json' \
  --labels data/practice/english/dataset.bots.30.txt \
  --lang en --model-out models/english-best.joblib
```

`--model-type auto` is the default and saves only the winning model track.
Force `logistic`, `hybridtext`, `histgb`, `extratrees` or `ensemble` to compare a
single track; `--folds` defaults to 5. For French substitute:

| Argument | French value |
| --- | --- |
| `--dataset-json` | `data/practice/french/dataset.posts&users.31.json` |
| `--labels` | `data/practice/french/dataset.bots.31.txt` |
| `--lang` | `fr` |
| `--model-out` / `--model` | `models/french-best.joblib` |

For English auxiliary augmentation, append:

```text
--aux-manifest data/self_collected/english/aux-manifest.pan19-en.json
--aux-weight 0.5
--aux-common-features-only
```

These are three flags on the same `train` or single-language `compete practice`
command, not separate commands. Normalize PAN first. The manifest may list
multiple labeled sources; see [its schema](../data/README.md#auxiliary-sources).
`--aux-weight` retains a deterministic fraction of each auxiliary source
(`0 < weight <= 1`, default `1`), rather than weighting individual losses.
`--aux-common-features-only` disables profile-, count- and timing-derived dense
features for all sources. Both policy flags require `--aux-manifest`.
Auxiliary accounts augment fits only, not primary validation or holdout scoring.

Evaluate a trusted saved bundle:

```bash
.venv/bin/python -m bot_or_not.evaluate \
  --dataset-json 'data/practice/english/dataset.posts&users.30.json' \
  --labels data/practice/english/dataset.bots.30.txt \
  --model models/english-best.joblib
```

Using the same primary dataset used to train the bundle reports
`primary_dataset_refit`, not independent generalization. The output also includes
the stored `selected_holdout` when available. Use the table above for French.

Generate predictions without labels:

```bash
.venv/bin/python -m bot_or_not.predict \
  --dataset-json 'data/practice/english/dataset.posts&users.30.json' \
  --model models/english-best.joblib --team-name my-team \
  --output my-team.detections.en.txt
```

Omit `--output` to use `[team_name].detections.[lang].txt` in the current
directory. For French use the French dataset/model and `.fr.txt` output.
The example uses practice input; replace it with the intended unlabeled dataset
for a real submission. Team names are sanitized for generated filenames.

## Final scoring

After optimize, replace these example paths with the actual selected bundles.
A bilingual optimize run stores them in `en/` and `fr/` beneath its run folder:

```bash
.venv/bin/python -m bot_or_not.compete final \
  --lang both \
  --model-en runs/SELECTED-OPTIMIZE-RUN/en/best-model.joblib \
  --model-fr runs/SELECTED-OPTIMIZE-RUN/fr/best-model.joblib \
  --team-name my-team --run-dir runs
```

Separate single-language optimize runs instead put `best-model.joblib` directly
in their own run folders. To score only English:

```bash
.venv/bin/python -m bot_or_not.compete final \
  --lang en --model runs/SELECTED-EN-RUN/best-model.joblib \
  --team-name my-team --run-dir runs
```

From the repository root, dataset discovery finds `dataset.posts&users.7.json`
(English) and `dataset.posts&users.8.json` (French). Discovery requires exactly
one root dataset per requested language; it does not hardcode those filenames.
Override with `--dataset-json` for one language or `--dataset-json-en` and
`--dataset-json-fr` for both. For French-only scoring use `--lang fr` and its model.

The bilingual final run writes:

- `runs/<timestamp>-both-<team>/en/[team_name].detections.en.txt`
- `runs/<timestamp>-both-<team>/fr/[team_name].detections.fr.txt`

These text files contain one predicted bot user ID per line and are the files
to attach to the competition submission email, not the model or JSON reports.

## Run artifacts and logs

Single-language folders use `runs/<timestamp>-en-<slug>/` or `-fr-<slug>/`.
Bilingual folders use `runs/<timestamp>-both-<slug>/`, with `summary.json` and
separate `en/` and `fr/` folders. Each language folder contains:

| Mode | Artifacts |
| --- | --- |
| All | `best-model.joblib`, `selection-report.json` |
| Optimize | `practice-evaluation-report.json`; `aux-sweep-report.json` when enabled |
| Practice | `evaluation-report.json`; detections when `--team-name` is supplied |
| Final | `prediction-report.json`, `[team_name].detections.[lang].txt` |

Practice evaluation stores both the selected holdout summary and a separate
refit-on-primary score. Final copies the supplied bundle into the run folder;
it does not retrain. Commands print machine-readable JSON to stdout and status
logs/progress to stderr. Set `BOT_OR_NOT_VERBOSE=0` to suppress status output.
