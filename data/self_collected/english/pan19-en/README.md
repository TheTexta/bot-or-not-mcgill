# pan19-en

English auxiliary data from the public labeled **PAN 2019 Author Profiling**
training archive ([official Zenodo source](https://zenodo.org/records/3692340)).
The raw archive, labels and dataset card are checked in; the normalized account
JSON must be generated locally.

## Outputs

- `dataset.posts&users.pan19-en.json`
- `dataset.bots.pan19-en.txt`
- `dataset-card.pan19-en.json`

The normalized `dataset.posts&users.pan19-en.json` artifact is generated locally
and gitignored because the file is larger than GitHub's 100 MB per-file limit.

## Normalize

After [Python setup](../../../../README.md#quick-start), run from the repository
root. This writes normalized outputs, including the labels and dataset card:

```powershell
.\.venv\Scripts\python -m bot_or_not.normalize_pan19 `
  --input-zip data\self_collected\english\pan19-en\raw\pan19-author-profiling-training-dataset-2019-02-18.zip `
  --output-dir data\self_collected\english\pan19-en `
  --dataset-id 2019
```

On macOS/Linux use `.venv/bin/python` with the same arguments, forward-slash
paths and shell line continuations. Then point training at:

- `data/self_collected/english/aux-manifest.pan19-en.json`

## Caveats

- PAN 2019 provides labeled author feeds, making it usable as auxiliary data
  after normalization.
- The source lacks profile metadata and tweet timestamps. Normalized posts use
  constant placeholder `created_at` values and empty profile strings except
  `username`, which is set to the raw author ID.
- Treat it as text-heavy augmentation, not rich behavioral metadata; use the
  common-features-only policy when mixing it with competition data.
- The checked-in [dataset card](dataset-card.pan19-en.json) records the source
  license as unspecified; verify upstream terms before redistributing data.
- See [auxiliary training and sweep policy](../../../../docs/workflows.md#optional-pan-sweep)
  for conservative source mixing and evaluation caveats.
