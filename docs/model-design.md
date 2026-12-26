# Model design and evaluation

The implemented system classifies accounts, not individual posts. English and
French use separate bundles and thresholds. Bilingual commands run the same
per-language workflow sequentially and aggregate artifacts; they do not train a
joint multilingual model.

## Features and model tracks

Base dense features in [`features.py`](../bot_or_not/features.py) include:

- `tweet_count`, `z_score`, profile-field lengths and empty-field flags.
- Means and standard deviations of post character/token lengths.
- URL, hashtag and mention rates, duplicate/unique-post ratios.
- Inter-post timing statistics and posting-hour entropy.

Extended features add username digit patterns, vocabulary diversity, punctuation
and casing ratios, retweet share, weekday entropy, burst/gap rates and related
activity summaries. They are used by `extratrees` and `hybridtext`, as well as the
ExtraTrees component of `ensemble`.

| Track | Representation and classifier |
| --- | --- |
| `logistic` | Character TF-IDF plus base dense features; calibrated logistic regression |
| `hybridtext` | Word/character TF-IDF timelines projected with SVD plus extended dense features; calibrated logistic regression |
| `histgb` | Base dense features; calibrated histogram gradient boosting |
| `extratrees` | Extended dense features; calibrated ExtraTrees |
| `ensemble` | Probability blend of `histgb` and `extratrees`, with cross-validated blend weights |

`train --model-type auto` compares all five tracks and persists only the winner.
The implemented competition utility is `2*TP - 6*FP - 2*FN`. Operating thresholds
maximize mean fold utility, preferring higher thresholds on ties; candidate
selection then ranks overall utility, fewer false positives, higher threshold
and a fixed model preference. See [`metrics.py`](../bot_or_not/metrics.py) and
[`modeling.py`](../bot_or_not/modeling.py) for the exact rules.

## Validation and evaluation

- **Manual train / practice:** reserve a deterministic stratified 20% primary
  holdout when class counts permit. Candidate comparison and threshold selection
  use cross-validation on the remaining primary accounts. The winner is scored
  once on the holdout, then refit on the full primary dataset for the saved
  artifact. Reports record when a holdout cannot be reserved.
- **Exact aliases:** matching account IDs or complete text timelines stay in the
  same group for holdout and out-of-fold validation. Aliases that cross fixed
  official-shard, practice, or primary/auxiliary boundaries cause an error.
- **Official-first optimize:** combines labeled official shards, using each
  shard as a held-out group for the exact shipped IDs `1, 3, 5` (English) and
  `2, 4, 6` (French). Grouped mode has no additional random holdout. Other source
  ID combinations fall back to stratified selection with the primary holdout.
  With disjoint inputs, practice data stay outside fits and are evaluated
  separately. The shipped practice datasets overlap official data and are
  rejected before training.
- **Auxiliary data:** fit-time augmentation only. Primary validation, threshold
  selection and primary holdout scoring do not use auxiliary accounts.
- **PAN sweep exception:** practice utility and false positives determine
  promotion between auxiliary trials. Practice is external to fitting but is
  then a selection set, not an untouched test set.
- **Saved-bundle evaluation:** evaluating the original primary dataset reports
  `primary_dataset_refit` and the stored `selected_holdout`, if available.
  That refit score is not independent evaluation. The automatic scope annotation
  compares dataset IDs; an arbitrary different ID does not prove data independence.

`modeling.py` owns `ValidationSelectionPlan`. Competition plans use the fold
membership and dataset IDs discovered by `data.py`. Callers provide either a
plan or the existing selection options.

See the [evaluation evidence](evaluation-evidence.md) for audit definitions and
limits of the saved practice scores.

## Source limitations

PAN 2019 lacks real profile metadata and per-post timestamps; its normalized
records contain placeholders. Treat it as text-heavy augmentation, not evidence
of temporal behavior. `--aux-common-features-only` disables profile-, count- and
timing-derived dense features across primary and auxiliary records.
`--aux-weight` subsamples auxiliary accounts deterministically; it is not a
sample-loss weight. The shipped auxiliary normalizers and manifests cover English;
manual training and single-language practice require auxiliary languages to match
the primary dataset.

TwiBot-20 graph neighbors are ignored by its normalizer, and the checked-in
public sample lacks labels. See the [data guide](../data/README.md) for provenance,
normalization recipes and safeguards.
