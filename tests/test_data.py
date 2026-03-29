from __future__ import annotations

import json
from pathlib import Path

import pytest

from bot_or_not.data import DatasetValidationError, load_dataset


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

