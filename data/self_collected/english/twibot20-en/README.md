# twibot20-en

This directory is reserved for raw or normalized English-only TwiBot-20 artefacts.

Expected normalized outputs:

- `dataset.posts&users.twibot20-en.json`
- `dataset.bots.twibot20-en.txt`
- `dataset-card.twibot20-en.json`

Normalize raw TwiBot-20 account JSON files with:

```powershell
.\.venv\Scripts\python -m bot_or_not.normalize_twibot20 `
  --input path\to\twibot20-train.json `
  --input path\to\twibot20-dev.json `
  --output-dir data\self_collected\english\twibot20-en `
  --dataset-id 1020
```

Notes:

- v1 ignores graph neighbor data entirely.
- If raw TwiBot-20 posts do not contain timestamps, the normalizer writes a constant placeholder `created_at` value instead of fabricating temporal activity.
- The public `TwiBot-20_sample.json` omits labels, so it is not directly trainable as an auxiliary source in this repository.
- The default public labeled auxiliary source is now `pan19-en`.
