# twibot20-en

This directory is reserved for raw or normalized English-only TwiBot-20 artefacts.
Upstream: [BunsenFeng/TwiBot-20](https://github.com/BunsenFeng/TwiBot-20).
The checked-in public sample is unlabeled; the recipe below requires separately
obtained labeled inputs, not just that sample.

## Outputs

- `dataset.posts&users.twibot20-en.json`
- `dataset.bots.twibot20-en.txt`
- `dataset-card.twibot20-en.json`

## Normalize

After [Python setup](../../../../README.md#quick-start), normalize labeled
English-only account JSON files from the repository root:

```powershell
.\.venv\Scripts\python -m bot_or_not.normalize_twibot20 `
  --input path\to\twibot20-train.json `
  --input path\to\twibot20-dev.json `
  --output-dir data\self_collected\english\twibot20-en `
  --dataset-id 1020
```

On macOS/Linux use `.venv/bin/python`, forward-slash paths and shell line
continuations. Every account needs a label in its raw record or a separate
`--labels-json` object mapping raw account IDs to `0` (human) / `1` (bot).
The command writes all three outputs and replaces existing files of those names.

## Caveats

- The normalizer ignores graph neighbor data entirely.
- Missing or unparseable post timestamps become constant placeholder `created_at`
  values rather than fabricated temporal activity.
- Public `TwiBot-20_sample.json` omits labels and is not directly trainable here.
  The provided labeled auxiliary source is [PAN 2019](../pan19-en/README.md).
- The normalizer assumes an English-only input slice; it does not translate or
  perform language filtering. Preserve upstream attribution and data terms.
- See the [data guide](../../../README.md#auxiliary-sources) for manifest rules.
