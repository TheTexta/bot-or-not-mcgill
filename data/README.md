# Data Layout

- `practice/english/`: shipped competition practice English dataset and labels
- `practice/french/`: shipped competition practice French dataset and labels
- `official/english/`: categorized competition English dataset and labels
- `official/french/`: categorized competition French dataset and labels
- `self_collected/english/`: your own English datasets
- `self_collected/french/`: your own French datasets

The code does not hardcode these directories. They exist to keep repository data organized as you add more training sources.

Exception: the opinionated `python -m bot_or_not.compete optimize` workflow now intentionally discovers:

- all labeled official shards under `official/<language>/` as the primary training pool
- exactly one labeled practice dataset under `practice/<language>/` as external evaluation

The lower-level `train`, `evaluate`, and `predict` commands still accept explicit file paths and do not require this layout.

For the first public labeled auxiliary-source integration, `self_collected/english/` now includes:

- `pan19-en/`: PAN 2019 English normalization recipe, labels, and dataset card
- `aux-manifest.pan19-en.json`: manifest passed to `--aux-manifest` or `compete optimize --pan-sweep`

The `twibot20-en/` directory remains available for raw/unlabeled TwiBot-20 sample inspection, but it is not the default auxiliary training source because the public sample omits labels.

The generated `pan19-en/dataset.posts&users.pan19-en.json` file is intentionally kept local because the normalized JSON exceeds GitHub's 100 MB file limit. Regenerate it from the checked-in raw archive when needed.
