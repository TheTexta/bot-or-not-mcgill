from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .schema import AccountExample, DatasetBundle, PostRecord, UserProfile

TOP_LEVEL_KEYS = frozenset({"id", "lang", "metadata", "posts", "users"})
POST_KEYS = frozenset({"text", "created_at", "id", "author_id", "lang"})
USER_KEYS = frozenset(
    {"id", "tweet_count", "z_score", "username", "name", "description", "location"}
)


class DatasetValidationError(ValueError):
    """Raised when a dataset does not match the expected practice schema."""


def load_labels(labels_path: str | Path) -> set[str]:
    path = Path(labels_path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    labels = {line for line in lines if line}
    if not labels:
        raise DatasetValidationError(f"Label file is empty: {path}")
    return labels


def load_dataset(
    dataset_json: str | Path,
    labels_path: str | Path | None = None,
    expected_lang: str | None = None,
) -> DatasetBundle:
    path = Path(dataset_json)
    blob = json.loads(path.read_text(encoding="utf-8"))
    _validate_top_level(blob, path)

    dataset_lang = str(blob["lang"])
    if expected_lang is not None and dataset_lang != expected_lang:
        raise DatasetValidationError(
            f"Dataset language {dataset_lang!r} does not match expected language {expected_lang!r}."
        )

    posts_by_author: dict[str, list[PostRecord]] = defaultdict(list)
    for index, post_blob in enumerate(blob["posts"]):
        _require_keys(post_blob, POST_KEYS, f"post[{index}]")
        post = PostRecord(
            post_id=str(post_blob["id"]),
            author_id=str(post_blob["author_id"]),
            text=str(post_blob["text"]),
            created_at=str(post_blob["created_at"]),
            lang=str(post_blob["lang"]),
        )
        posts_by_author[post.author_id].append(post)

    for author_posts in posts_by_author.values():
        author_posts.sort(key=lambda post: post.created_at)

    labels = load_labels(labels_path) if labels_path else None
    accounts: list[AccountExample] = []
    seen_user_ids: set[str] = set()
    for index, user_blob in enumerate(blob["users"]):
        _require_keys(user_blob, USER_KEYS, f"user[{index}]")
        account_id = str(user_blob["id"])
        if account_id in seen_user_ids:
            raise DatasetValidationError(f"Duplicate user id {account_id!r} in {path}.")
        seen_user_ids.add(account_id)

        account_posts = tuple(posts_by_author.get(account_id, []))
        tweet_count = int(user_blob["tweet_count"])
        if tweet_count != len(account_posts):
            raise DatasetValidationError(
                f"user {account_id!r} declares tweet_count={tweet_count} but joined post count is {len(account_posts)}."
            )

        profile = UserProfile(
            account_id=account_id,
            username=str(user_blob["username"]),
            name=str(user_blob["name"]),
            description=str(user_blob["description"]),
            location=str(user_blob["location"]),
            tweet_count=tweet_count,
            z_score=float(user_blob["z_score"]),
            raw=dict(user_blob),
        )
        label = int(account_id in labels) if labels is not None else None
        accounts.append(
            AccountExample(
                account_id=account_id,
                lang=dataset_lang,
                profile=profile,
                posts=account_posts,
                label=label,
            )
        )

    unknown_authors = sorted(set(posts_by_author) - seen_user_ids)
    if unknown_authors:
        raise DatasetValidationError(
            f"Found posts with unknown author ids: {unknown_authors[:5]!r}"
        )

    if labels is not None:
        unknown_labels = sorted(labels - seen_user_ids)
        if unknown_labels:
            raise DatasetValidationError(
                f"Label file contains unknown account ids: {unknown_labels[:5]!r}"
            )

    return DatasetBundle(
        dataset_id=int(blob["id"]),
        lang=dataset_lang,
        metadata=dict(blob["metadata"]),
        accounts=tuple(accounts),
        source_path=str(path),
    )


def ensure_labeled(dataset: DatasetBundle) -> None:
    if any(account.label is None for account in dataset.accounts):
        raise DatasetValidationError(
            f"Dataset {dataset.source_path} is missing labels; provide a dataset.bots file for training or evaluation."
        )


def _validate_top_level(blob: object, path: Path) -> None:
    if not isinstance(blob, dict):
        raise DatasetValidationError(f"{path} does not contain a JSON object at the top level.")
    _require_keys(blob, TOP_LEVEL_KEYS, str(path))
    if not isinstance(blob["posts"], list):
        raise DatasetValidationError(f"{path} field 'posts' must be a list.")
    if not isinstance(blob["users"], list):
        raise DatasetValidationError(f"{path} field 'users' must be a list.")
    if not isinstance(blob["metadata"], dict):
        raise DatasetValidationError(f"{path} field 'metadata' must be an object.")


def _require_keys(blob: dict[str, object], required_keys: frozenset[str], label: str) -> None:
    missing = sorted(required_keys - set(blob))
    if missing:
        raise DatasetValidationError(f"{label} is missing required keys: {missing}")

