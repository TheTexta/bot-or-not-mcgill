# pan19-en

This directory contains the normalized English slice of the public labeled **PAN 2019 Author Profiling** training dataset.

Expected normalized outputs:

- `dataset.posts&users.pan19-en.json`
- `dataset.bots.pan19-en.txt`
- `dataset-card.pan19-en.json`

The normalized `dataset.posts&users.pan19-en.json` artifact is generated locally and gitignored because the file is larger than GitHub's 100 MB per-file limit.

Normalize the official Zenodo training archive with:

```powershell
.\.venv\Scripts\python -m bot_or_not.normalize_pan19 `
  --input-zip data\self_collected\english\pan19-en\raw\pan19-author-profiling-training-dataset-2019-02-18.zip `
  --output-dir data\self_collected\english\pan19-en `
  --dataset-id 2019
```

Then point training at:

- `data/self_collected/english/aux-manifest.pan19-en.json`

Notes:

- PAN 2019 provides labeled author feeds, so this source is directly trainable as an auxiliary dataset.
- The source does not include profile metadata or tweet timestamps in the training XML, so normalized posts use a constant placeholder `created_at` and empty profile strings except for `username`, which is set to the raw author id.
- This source is best treated as text-heavy account augmentation rather than a rich behavioral metadata source.
