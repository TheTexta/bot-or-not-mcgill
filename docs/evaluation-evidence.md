# Split audit and evaluation evidence

## Evidence status

The historical run `runs/20260404T162558Z-both-official-first-optimize/`
is preserved unchanged. Its reported scores have **not** been reproduced. The
reports identify training dataset IDs and paths but do not establish the SHA-256
checksums of the exact bytes used at the time. Current input hashes must not be
retroactively presented as historical training hashes.

The saved selected trials are `official_only`, without auxiliary sources:

| Language | Official training IDs | Practice ID / accounts | Saved practice F1 | TP / FP / FN / TN | Chosen threshold |
| --- | --- | --- | --- | --- | --- |
| English | 1, 3, 5 / 945 accounts | 30 / 275 | 0.9523809524 | 60 / 0 / 6 / 209 | 0.54249992878493 |
| French | 2, 4, 6 / 626 accounts | 31 / 171 | 1.0 | 27 / 0 / 0 / 144 | 0.5605158618094801 |

These are **overlapping practice evaluations**, not independent held-out
generalisation results. Their original `evaluation_scope: labeled_dataset` labels
remain intact; that historical label alone does not demonstrate independence.
There is no independently labelled, content-independent evaluation evidence yet.

## Current local byte audit

Run from the repository root, without models or network access:

```bash
.venv/bin/python -m bot_or_not.split_audit --data-root data --lang both \
  --output docs/split-audit-current.json
```

The checked-in JSON is a deterministic, sanitized report of the currently available
six official and two practice files, including French official4/6 (which were not
included in the earlier review's raw-content comparison). Its file and label hashes
identify this audit's inputs, not historical training bytes. No source dataset,
label, model or saved historical report was modified. Re-running after changing
inputs intentionally changes the report and its hashes.

| Current practice vs all same-language official shards | Account-ID matches | Exact complete text timelines | ID-stripped full payloads | Conflicting matched signatures |
| --- | --- | --- | --- | --- |
| English, 275 practice vs 945 official | 0 | 252 | 0 | 0 |
| French, 171 practice vs 626 official | 0 | 164 | 131 | 0 |

No exact ID, text-timeline or full-payload repeats were found within or between
official shards, or within each practice shard. This does not establish absence of
near duplicates. All reported shared signatures had consistent bot/human labels.
English text matches must not be described as identical complete records.

### Fingerprint and counting contract (`exact-account-alias-v1`)

- **ID:** compare string-normalized account IDs. No IDs are emitted by the audit.
- **Text:** SHA-256 of the sorted complete list of post texts, encoded as canonical
  JSON (`sort_keys=True, ensure_ascii=False`, Python default separators). Post order
  is ignored; repeated post occurrences are preserved. No case, whitespace,
  Unicode or fuzzy normalization is performed.
- **Full:** SHA-256 of a canonical object containing every user field except `id`
  and the sorted canonical list of every post field except `id` and `author_id`.
  Profile fields, timestamps, language and additional raw payload fields remain.
  Labels and dataset metadata are not identity fields. The loader preserves raw
  post fields for this comparison; models continue using the existing features.
- **Multisets:** overlap is `sum(min(left_count, right_count))` per signature, not
  Cartesian pairings or just distinct-signature counts. Pooled official counts are
  compared to practice counts. Shard pairs and intra-shard/split repeats are also
  reported. Label conflicts count signatures with more than one known label, not
  arbitrarily paired conflicting occurrences. Fingerprints never include labels.
- **Near-duplicate policy:** this implementation detects exact equality only. It
  does not detect paraphrases, edited/partial timelines, semantic similarity or
  shared authors under entirely different content. Before an independent-content
  claim, freeze a source/entity and near-duplicate review policy separately and
  document its checks and exclusions. Zero exact matches alone is insufficient.

Reports contain only aggregate counts, repository-relative paths and file hashes;
no account text, profile values, IDs or per-account hashes are published.

## Split safety now implemented

Development splitting takes the transitive union of equal normalized account IDs
or complete text timelines. Full-payload equality necessarily implies text equality
under these definitions. Conservatively, all empty timelines are grouped together;
conflicting labels within any alias group stop splitting rather than being voted
away. This may make a dataset unsplittable and does not assert that all empty
accounts represent the same real person.

- Random holdout construction stratifies **group representatives**, then expands
  complete groups. The requested fraction is a group fraction; account fractions
  can differ when group sizes differ. A requested grouped holdout that cannot be
  formed fails clearly rather than silently disappearing. Unique-account small-data
  behavior retains the existing documented-in-report holdout-disabled fallback.
- OOF construction uses stratified group folds when aliases exist and requires
  sufficient independent groups per class. No alias is split between fit and
  validation. With no aliases, the existing stratified account split is retained.
- Predefined official fold assignments are not rewritten. Aliases within a shard
  are allowed; aliases across fixed shard boundaries fail before model fitting.
  Whole official dataset constraints are preserved, not quietly relaxed.
- Fixed train/practice and primary/auxiliary boundaries reject exact aliases and
  label conflicts, including ID-renamed ones. The shipped official/practice pairing
  therefore now **fails the optimize boundary guard**. There is no bypass flag,
  silent row dropping, or automatic movement of practice data into training.
  Correcting that requires an explicitly designed new data/split version.
- The saved estimator still refits on all primary data **after** its selected
  holdout assessment. That estimator cannot then be evaluated on that same holdout
  as if it remained unseen. Auxiliary data are rejected if they alias any primary
  account, including one that could enter the holdout.

Estimator-internal probability calibration (`CalibratedClassifierCV(cv=3)`) is
unchanged and does not group its internal training folds. The outer holdout/OOF
boundary keeps their aliases out of that entire estimator fit, but internal
calibration folds are not additional content-independent evaluation evidence.
Grouping calibration itself remains a separate modeling follow-up before any
broader claim that every internal resampling boundary is group-aware.

New CV summaries identify `oof_selection`; selected primary holdout summaries identify
`primary_heldout_evaluation`. Same-primary saved-model evaluation remains
`primary_dataset_refit`; other low-level evaluations retain `labeled_dataset` and
explicitly state that independence is not established by that score. The split audit
identifies overlapping practice scope. Low-level `evaluate` cannot reconstruct a
historical model's training content from dataset IDs, and is not a final independent
evaluation gate.

The optional PAN sweep historically uses practice utility and false positives to
promote trials. For such runs practice is **development/model-selection data**, not
a final held-out result. This behavior is not attributed to the cited official-only
artifacts, which contain no PAN sweep. The strengthened data guard does not turn
practice-selected trials into independent evidence.

## Final-evaluation protocol — planned, not executed

1. **Data/label gate.** Obtain legitimately usable, independently labelled accounts
   with documented source, collection time, language, label provenance and entity
   grouping. Do not use root unlabeled submission files as labelled performance
   evidence. Resolve label conflicts before freezing data. Preserve originals.
2. **Freeze inputs and boundaries.** Write an immutable versioned manifest listing
   each dataset and label file's SHA-256, role (train/development/final), language,
   account/label counts, grouping-policy version and split assignments/seed. Store
   sensitive assignments privately; publish aggregate evidence only. Compute alias
   components across **all** inputs, not independently per split, then enforce zero
   cross-boundary ID/text/full matches. Resolve shared-source/entity and near-duplicate
   concerns under a predeclared policy. Preserve any official whole-shard constraints;
   reject incompatible boundaries instead of weakening them after seeing scores.
3. **Freeze choices before final labels/results are inspected.** Record source code
   revision/local diff, dependency lock hash, feature version, candidate families,
   auxiliary sources/weights, fit/calibration policy, utility/threshold selection rule,
   seed, final chosen language-specific model/threshold/ensemble weights and model
   artifact checksum. Keep all tuning, PAN promotion and threshold selection inside
   development data only. A final set used for any promotion becomes development.
4. **Choose the evidence boundary in advance.** Prefer a truly new independent final
   set. If unavailable, use grouped nested validation: outer groups held from all
   feature fitting, calibration, candidate/ensemble/threshold selection; all choices
   made only in inner folds. Existing single-level official OOF selection is **not**
   nested evaluation. This follow-up has not implemented or run a nested evaluator.
5. **One frozen assessment.** With separate approval for expensive work, fit on the
   allowed inputs and assess the untouched final/outer groups once. Save per-language
   counts, TP/FP/FN/TN, threshold, F1/utility and suitable uncertainty/group-level
   summaries, plus audit and input/config/model hashes. State whether the result is
   independent-final, grouped/nested held-out, OOF selection, overlapping practice,
   or primary refit. Do not replace original historical artifacts.
6. **Claim gate.** Only promote a generalisation claim after reviewing that evidence
   and its population/source limitations. New labels/data, explicit frozen choices,
   near-duplicate/entity checks and an approved actual assessment are still pending.

## Verification scope

The offline suite uses synthetic accounts and mocked estimators to test multiset
counting, ID-renamed aliases, raw payload preservation, intra-/cross-shard repeats,
label conflicts, grouped holdout/OOF separation, fixed official folds, auxiliary
boundaries and sanitized CLI output/checksums. Passing it demonstrates split and
workflow contracts, not the numerical reproduction of historical F1. Live smoke,
real model training/evaluation, downloads and infrastructure operations are not
part of this follow-up.
