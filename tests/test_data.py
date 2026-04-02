from __future__ import annotations

import json
from pathlib import Path

import pytest

from bot_or_not.data import (
    DatasetValidationError,
    ensure_unique_account_ids,
    load_auxiliary_sources,
    load_dataset,
)


def test_load_dataset_sorts_posts_and_keeps_short_accounts(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.posts&users.test.json"
    labels_path = tmp_path / "dataset.bots.test.txt"
    dataset_path.write_text(
        json.dumps(
            {
                "id": 999,
                "lang": "en",
                "metadata": {"note": "test"},
                "posts": [
                    {
                        "text": "later",
                        "created_at": "2024-03-16T02:00:00.000Z",
                        "id": "post-2",
                        "author_id": "user-1",
                        "lang": "en",
                    },
                    {
                        "text": "earlier",
                        "created_at": "2024-03-16T01:00:00.000Z",
                        "id": "post-1",
                        "author_id": "user-1",
                        "lang": "en",
                    },
                    {
                        "text": "single",
                        "created_at": "2024-03-16T03:00:00.000Z",
                        "id": "post-3",
                        "author_id": "user-2",
                        "lang": "en",
                    },
                ],
                "users": [
                    {
                        "id": "user-1",
                        "tweet_count": 2,
                        "z_score": 1.5,
                        "username": "alpha",
                        "name": "Alpha",
                        "description": "",
                        "location": "",
                    },
                    {
                        "id": "user-2",
                        "tweet_count": 1,
                        "z_score": -0.5,
                        "username": "beta",
                        "name": "Beta",
                        "description": "desc",
                        "location": "montreal",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    labels_path.write_text("user-1\n", encoding="utf-8")

    dataset = load_dataset(dataset_path, labels_path=labels_path, expected_lang="en")

    assert dataset.dataset_id == 999
    assert [post.post_id for post in dataset.accounts[0].posts] == ["post-1", "post-2"]
    assert dataset.accounts[0].label == 1
    assert dataset.accounts[1].label == 0
    assert len(dataset.accounts[1].posts) == 1


def test_load_dataset_rejects_unknown_labels(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.posts&users.test.json"
    labels_path = tmp_path / "dataset.bots.test.txt"
    dataset_path.write_text(
        json.dumps(
            {
                "id": 10,
                "lang": "en",
                "metadata": {},
                "posts": [],
                "users": [
                    {
                        "id": "user-1",
                        "tweet_count": 0,
                        "z_score": 0.0,
                        "username": "alpha",
                        "name": "Alpha",
                        "description": "",
                        "location": "",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    labels_path.write_text("missing-user\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        load_dataset(dataset_path, labels_path=labels_path, expected_lang="en")


def test_load_auxiliary_sources_rejects_language_mismatch(tmp_path: Path) -> None:
    dataset_path, labels_path = _write_competition_dataset(
        tmp_path / "aux",
        dataset_id=200,
        lang="en",
        account_ids=("user-1",),
        bot_ids={"user-1"},
    )
    manifest_path = tmp_path / "aux-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "lang": "fr",
                "sources": [
                    {
                        "name": "twibot20-en",
                        "dataset_json": str(dataset_path),
                        "labels": str(labels_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        load_auxiliary_sources(manifest_path, expected_lang="en")


def test_load_auxiliary_sources_rejects_empty_labels_file(tmp_path: Path) -> None:
    dataset_path, labels_path = _write_competition_dataset(
        tmp_path / "aux-empty",
        dataset_id=201,
        lang="en",
        account_ids=("user-1",),
        bot_ids=set(),
    )
    labels_path.write_text("", encoding="utf-8")
    manifest_path = tmp_path / "aux-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "lang": "en",
                "sources": [
                    {
                        "name": "twibot20-en",
                        "dataset_json": str(dataset_path),
                        "labels": str(labels_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        load_auxiliary_sources(manifest_path, expected_lang="en")


def test_ensure_unique_account_ids_rejects_duplicate_normalized_accounts(tmp_path: Path) -> None:
    primary_dataset_path, primary_labels_path = _write_competition_dataset(
        tmp_path / "primary",
        dataset_id=30,
        lang="en",
        account_ids=("dup-user",),
        bot_ids={"dup-user"},
    )
    auxiliary_dataset_path, auxiliary_labels_path = _write_competition_dataset(
        tmp_path / "aux",
        dataset_id=1020,
        lang="en",
        account_ids=("dup-user",),
        bot_ids={"dup-user"},
    )
    manifest_path = tmp_path / "aux-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "lang": "en",
                "sources": [
                    {
                        "name": "twibot20-en",
                        "dataset_json": str(auxiliary_dataset_path),
                        "labels": str(auxiliary_labels_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    primary_dataset = load_dataset(primary_dataset_path, labels_path=primary_labels_path, expected_lang="en")
    auxiliary_sources = load_auxiliary_sources(manifest_path, expected_lang="en")

    with pytest.raises(DatasetValidationError):
        ensure_unique_account_ids(primary_dataset, auxiliary_sources)


def _write_competition_dataset(
    directory: Path,
    *,
    dataset_id: int,
    lang: str,
    account_ids: tuple[str, ...],
    bot_ids: set[str],
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    dataset_path = directory / f"dataset.posts&users.{dataset_id}.json"
    labels_path = directory / f"dataset.bots.{dataset_id}.txt"

    posts = []
    users = []
    for index, account_id in enumerate(account_ids):
        posts.append(
            {
                "text": f"post-{account_id}",
                "created_at": f"2024-03-16T0{index}:00:00.000Z",
                "id": f"{account_id}-post-1",
                "author_id": account_id,
                "lang": lang,
            }
        )
        users.append(
            {
                "id": account_id,
                "tweet_count": 1,
                "z_score": float(index),
                "username": account_id,
                "name": account_id.title(),
                "description": "",
                "location": "",
            }
        )

    dataset_path.write_text(
        json.dumps(
            {
                "id": dataset_id,
                "lang": lang,
                "metadata": {"source": "test"},
                "posts": posts,
                "users": users,
            }
        ),
        encoding="utf-8",
    )
    labels_path.write_text(
        "".join(f"{account_id}\n" for account_id in account_ids if account_id in bot_ids),
        encoding="utf-8",
    )
    return dataset_path, labels_path

