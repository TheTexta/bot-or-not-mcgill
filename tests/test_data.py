from __future__ import annotations

import json
from pathlib import Path

import pytest

from bot_or_not.data import (
    describe_labeled_sources,
    discover_competition_language_data,
    discover_root_final_dataset_json,
    discover_split_sources,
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


def test_discover_split_sources_loads_and_sorts_labeled_datasets(tmp_path: Path) -> None:
    _write_competition_dataset(
        tmp_path / "official" / "english",
        dataset_id=3,
        lang="en",
        account_ids=("user-3a", "user-3b"),
        bot_ids={"user-3a"},
    )
    _write_competition_dataset(
        tmp_path / "official" / "english",
        dataset_id=1,
        lang="en",
        account_ids=("user-1a", "user-1b"),
        bot_ids={"user-1a"},
    )

    sources = discover_split_sources(tmp_path, split="official", lang="en")

    assert [source.dataset.dataset_id for source in sources] == [1, 3]
    assert describe_labeled_sources(sources) == [
        {
            "dataset_id": 1,
            "dataset_json": str(tmp_path / "official" / "english" / "dataset.posts&users.1.json"),
            "labels_path": str(tmp_path / "official" / "english" / "dataset.bots.1.txt"),
            "account_count": 2,
        },
        {
            "dataset_id": 3,
            "dataset_json": str(tmp_path / "official" / "english" / "dataset.posts&users.3.json"),
            "labels_path": str(tmp_path / "official" / "english" / "dataset.bots.3.txt"),
            "account_count": 2,
        },
    ]


def test_discover_competition_language_data_combines_official_and_finds_grouped_validation(tmp_path: Path) -> None:
    for dataset_id in (1, 3, 5):
        _write_competition_dataset(
            tmp_path / "official" / "english",
            dataset_id=dataset_id,
            lang="en",
            account_ids=(f"user-{dataset_id}-a", f"user-{dataset_id}-b"),
            bot_ids={f"user-{dataset_id}-a"},
        )
    _write_competition_dataset(
        tmp_path / "practice" / "english",
        dataset_id=30,
        lang="en",
        account_ids=("practice-a", "practice-b"),
        bot_ids={"practice-a"},
    )

    discovered = discover_competition_language_data(tmp_path, lang="en")

    assert [source.dataset.dataset_id for source in discovered.official_sources] == [1, 3, 5]
    assert discovered.official_dataset.dataset_id == 9101
    assert len(discovered.official_dataset.accounts) == 6
    assert discovered.grouped_validation_dataset_ids == (1, 3, 5)
    assert discovered.grouped_validation_fold_ids == (0, 0, 1, 1, 2, 2)
    assert discovered.practice_source.dataset.dataset_id == 30


def test_discover_competition_language_data_rejects_overlap_between_official_and_practice(tmp_path: Path) -> None:
    _write_competition_dataset(
        tmp_path / "official" / "english",
        dataset_id=1,
        lang="en",
        account_ids=("dup-user",),
        bot_ids={"dup-user"},
    )
    _write_competition_dataset(
        tmp_path / "practice" / "english",
        dataset_id=30,
        lang="en",
        account_ids=("dup-user",),
        bot_ids={"dup-user"},
    )

    with pytest.raises(DatasetValidationError):
        discover_competition_language_data(tmp_path, lang="en")


def test_discover_root_final_dataset_json_finds_single_english_candidate(tmp_path: Path) -> None:
    _write_unlabeled_final_dataset(tmp_path, dataset_id=36, lang="en", account_ids=("en-user",))
    _write_unlabeled_final_dataset(tmp_path, dataset_id=37, lang="fr", account_ids=("fr-user",))

    discovered = discover_root_final_dataset_json(tmp_path, lang="en")

    assert discovered == str((tmp_path / "dataset.posts&users.36.json").resolve())


def test_discover_root_final_dataset_json_finds_single_french_candidate(tmp_path: Path) -> None:
    _write_unlabeled_final_dataset(tmp_path, dataset_id=36, lang="en", account_ids=("en-user",))
    _write_unlabeled_final_dataset(tmp_path, dataset_id=37, lang="fr", account_ids=("fr-user",))

    discovered = discover_root_final_dataset_json(tmp_path, lang="fr")

    assert discovered == str((tmp_path / "dataset.posts&users.37.json").resolve())


def test_discover_root_final_dataset_json_rejects_missing_language(tmp_path: Path) -> None:
    _write_unlabeled_final_dataset(tmp_path, dataset_id=36, lang="en", account_ids=("en-user",))

    with pytest.raises(DatasetValidationError, match="No root-level unlabeled final dataset"):
        discover_root_final_dataset_json(tmp_path, lang="fr")


def test_discover_root_final_dataset_json_rejects_multiple_same_language_candidates(tmp_path: Path) -> None:
    _write_unlabeled_final_dataset(tmp_path, dataset_id=36, lang="en", account_ids=("en-user-a",))
    _write_unlabeled_final_dataset(tmp_path, dataset_id=38, lang="en", account_ids=("en-user-b",))

    with pytest.raises(DatasetValidationError, match="Multiple root-level unlabeled final datasets"):
        discover_root_final_dataset_json(tmp_path, lang="en")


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


def _write_unlabeled_final_dataset(
    directory: Path,
    *,
    dataset_id: int,
    lang: str,
    account_ids: tuple[str, ...],
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    dataset_path = directory / f"dataset.posts&users.{dataset_id}.json"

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
    return dataset_path
