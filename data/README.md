# Data Layout

Competition inputs and optional auxiliary sources for account-level detection.
Set up Python using the [root README](../README.md#quick-start); no data download
or normalization is needed for the default official-first workflow.

## Layout and discovery

| Location | Role |
| --- | --- |
| `practice/english/`, `practice/french/` | Labeled practice datasets `30` and `31` |
| `official/english/`, `official/french/` | Labeled official shards `1, 3, 5` and `2, 4, 6` |
| `self_collected/english/`, `self_collected/french/` | Auxiliary-source locations; shipped recipes cover English |
| Repository-root `dataset.posts&users.7.json`, `.8.json` | Unlabeled final English and French inputs |

`compete optimize --data-root data` discovers all official shards and requires
exactly one labeled practice dataset per language. Each discovered JSON needs a
matching `dataset.bots.<suffix>.txt`. Official data are the primary training pool;
practice is external to fits. Discovery rejects overlapping account IDs.
The low-level train/evaluate/predict commands accept explicit paths instead.
See [workflows](../docs/workflows.md) for commands and the PAN sweep exception.

## Dataset schema

All sources must normalize to the same competition JSON shape:

- Top level: `id`, `lang`, `metadata`, `posts`, `users`.
- Posts: `text`, `created_at`, `id`, `author_id`, `lang`.
- Users: `id`, `tweet_count`, `z_score`, `username`, `name`, `description`, `location`.
- Labels: nonempty text file containing one **bot** user ID per line; other
  users in a labeled dataset are treated as human.

The loader checks required fields, requested language, duplicate users, unknown
post authors/label IDs, and `tweet_count` against joined posts. Source IDs must
remain unique when combining datasets; auxiliary normalizers prefix account IDs.

## Auxiliary sources

- [PAN 2019 English](self_collected/english/pan19-en/README.md): labeled source,
  raw archive, normalization recipe and dataset card. Its generated JSON is
  gitignored because it exceeds GitHub's 100 MB limit; generate it locally before
  using `aux-manifest.pan19-en.json` or `--pan-sweep`.
- [TwiBot-20 English](self_collected/english/twibot20-en/README.md): raw sample
  reference only by default; the public sample has no labels and is not trainable.

An auxiliary manifest is a JSON object with `lang` and `sources`; each source
has `name`, `dataset_json` and `labels`. Paths are read relative to the process
working directory, **not** the manifest directory. Use the checked-in
[`aux-manifest.pan19-en.json`](self_collected/english/aux-manifest.pan19-en.json)
as the concrete pattern. Preserve provenance, source terms and placeholder-field
warnings; normalized data do not grant additional redistribution rights.
