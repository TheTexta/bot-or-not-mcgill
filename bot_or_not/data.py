from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import AccountExample, DatasetBundle, PostRecord, UserProfile

TOP_LEVEL_KEYS = frozenset({"id", "lang", "metadata", "posts", "users"})
POST_KEYS = frozenset({"text", "created_at", "id", "author_id", "lang"})
USER_KEYS = frozenset(
    {"id", "tweet_count", "z_score", "username", "name", "description", "location"}
)
AUXILIARY_MANIFEST_KEYS = frozenset({"lang", "sources"})
AUXILIARY_SOURCE_KEYS = frozenset({"name", "dataset_json", "labels"})
LANGUAGE_DIRECTORY_NAMES = {"en": "english", "fr": "french"}
OFFICIAL_GROUPED_VALIDATION_IDS = {
    "en": (1, 3, 5),
    "fr": (2, 4, 6),
}


@dataclass(frozen=True, slots=True)
class AuxiliarySource:
    name: str
    dataset: DatasetBundle
    dataset_json: str
    labels_path: str


@dataclass(frozen=True, slots=True)
class LabeledDatasetSource:
    dataset: DatasetBundle
    dataset_json: str
    labels_path: str


@dataclass(frozen=True, slots=True)
class CompetitionLanguageData:
    lang: str
    official_sources: tuple[LabeledDatasetSource, ...]
    official_dataset: DatasetBundle
    grouped_validation_fold_ids: tuple[int, ...] | None
    grouped_validation_dataset_ids: tuple[int, ...]
    practice_source: LabeledDatasetSource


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
            raw=dict(post_blob),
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


def load_auxiliary_sources(
    manifest_path: str | Path,
    expected_lang: str | None = None,
) -> tuple[AuxiliarySource, ...]:
    path = Path(manifest_path)
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        raise DatasetValidationError(f"{path} does not contain a JSON object at the top level.")
    _require_keys(blob, AUXILIARY_MANIFEST_KEYS, str(path))
    if not isinstance(blob["sources"], list):
        raise DatasetValidationError(f"{path} field 'sources' must be a list.")

    manifest_lang = str(blob["lang"])
    if expected_lang is not None and manifest_lang != expected_lang:
        raise DatasetValidationError(
            f"Auxiliary manifest language {manifest_lang!r} does not match expected language {expected_lang!r}."
        )

    sources: list[AuxiliarySource] = []
    seen_names: set[str] = set()
    for index, source_blob in enumerate(blob["sources"]):
        if not isinstance(source_blob, dict):
            raise DatasetValidationError(f"source[{index}] in {path} must be an object.")
        _require_keys(source_blob, AUXILIARY_SOURCE_KEYS, f"source[{index}]")
        source_name = str(source_blob["name"]).strip()
        if not source_name:
            raise DatasetValidationError(f"source[{index}] in {path} has an empty name.")
        if source_name in seen_names:
            raise DatasetValidationError(f"Duplicate auxiliary source name {source_name!r} in {path}.")
        seen_names.add(source_name)

        dataset_json = str(source_blob["dataset_json"])
        labels_path = str(source_blob["labels"])
        dataset = load_dataset(
            dataset_json,
            labels_path=labels_path,
            expected_lang=manifest_lang,
        )
        sources.append(
            AuxiliarySource(
                name=source_name,
                dataset=dataset,
                dataset_json=dataset_json,
                labels_path=labels_path,
            )
        )

    _ensure_unique_accounts_across_datasets([source.dataset for source in sources])
    return tuple(sources)


def ensure_unique_account_ids(
    primary_dataset: DatasetBundle,
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource],
) -> None:
    _ensure_unique_accounts_across_datasets(
        [primary_dataset, *(source.dataset for source in auxiliary_sources)]
    )


def describe_auxiliary_sources(
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource],
) -> list[dict[str, object]]:
    return [
        {
            "name": source.name,
            "dataset_id": source.dataset.dataset_id,
            "dataset_json": source.dataset_json,
            "labels_path": source.labels_path,
            "account_count": len(source.dataset.accounts),
        }
        for source in auxiliary_sources
    ]


def describe_labeled_sources(
    sources: tuple[LabeledDatasetSource, ...] | list[LabeledDatasetSource],
) -> list[dict[str, object]]:
    return [
        {
            "dataset_id": source.dataset.dataset_id,
            "dataset_json": source.dataset_json,
            "labels_path": source.labels_path,
            "account_count": len(source.dataset.accounts),
        }
        for source in sources
    ]


def discover_split_sources(
    data_root: str | Path,
    *,
    split: str,
    lang: str,
) -> tuple[LabeledDatasetSource, ...]:
    language_dir = _language_directory_name(lang)
    base_dir = Path(data_root) / split / language_dir
    if not base_dir.exists():
        raise DatasetValidationError(f"Expected dataset directory does not exist: {base_dir}")

    sources: list[LabeledDatasetSource] = []
    seen_dataset_ids: set[int] = set()
    for dataset_json in sorted(base_dir.glob("dataset.posts&users.*.json")):
        labels_path = dataset_json.with_name(
            dataset_json.name.replace("posts&users", "bots").replace(".json", ".txt")
        )
        if not labels_path.exists():
            raise DatasetValidationError(
                f"Missing labels file for discovered dataset {dataset_json}: expected {labels_path}"
            )
        dataset = load_dataset(dataset_json, labels_path=labels_path, expected_lang=lang)
        if dataset.dataset_id in seen_dataset_ids:
            raise DatasetValidationError(
                f"Duplicate dataset id {dataset.dataset_id!r} discovered under {base_dir}."
            )
        seen_dataset_ids.add(dataset.dataset_id)
        sources.append(
            LabeledDatasetSource(
                dataset=dataset,
                dataset_json=str(dataset_json),
                labels_path=str(labels_path),
            )
        )

    sources.sort(key=lambda source: source.dataset.dataset_id)
    return tuple(sources)


def discover_competition_language_data(
    data_root: str | Path,
    *,
    lang: str,
) -> CompetitionLanguageData:
    resolved_data_root = Path(data_root)
    official_sources = discover_split_sources(data_root, split="official", lang=lang)
    if not official_sources:
        raise DatasetValidationError(f"No official labeled datasets discovered for language {lang!r}.")

    practice_sources = discover_split_sources(data_root, split="practice", lang=lang)
    if len(practice_sources) != 1:
        raise DatasetValidationError(
            f"Expected exactly one labeled practice dataset for language {lang!r}, found {len(practice_sources)}."
        )

    ensure_disjoint_datasets(
        [
            *(source.dataset for source in official_sources),
            practice_sources[0].dataset,
        ]
    )

    official_dataset = _combine_labeled_sources(
        official_sources,
        data_root=resolved_data_root,
        split="official",
        lang=lang,
    )
    grouped_validation_fold_ids, grouped_validation_dataset_ids = _build_grouped_validation_plan(
        official_sources,
        lang=lang,
    )
    return CompetitionLanguageData(
        lang=lang,
        official_sources=official_sources,
        official_dataset=official_dataset,
        grouped_validation_fold_ids=grouped_validation_fold_ids,
        grouped_validation_dataset_ids=grouped_validation_dataset_ids,
        practice_source=practice_sources[0],
    )


def discover_root_final_dataset_json(
    base_dir: str | Path,
    *,
    lang: str,
) -> str:
    resolved_base_dir = Path(base_dir)
    if not resolved_base_dir.exists():
        raise DatasetValidationError(
            f"Final dataset discovery directory does not exist: {resolved_base_dir}"
        )

    matching_paths: list[Path] = []
    for dataset_json in sorted(resolved_base_dir.glob("dataset.posts&users.*.json")):
        dataset = load_dataset(dataset_json)
        if dataset.lang == lang:
            matching_paths.append(dataset_json.resolve())

    if not matching_paths:
        raise DatasetValidationError(
            f"No root-level unlabeled final dataset was discovered for language {lang!r} under "
            f"{resolved_base_dir.resolve()}. Pass the dataset path explicitly."
        )
    if len(matching_paths) > 1:
        rendered_paths = ", ".join(str(path) for path in matching_paths)
        raise DatasetValidationError(
            f"Multiple root-level unlabeled final datasets were discovered for language {lang!r} under "
            f"{resolved_base_dir.resolve()}: {rendered_paths}. Pass the dataset path explicitly."
        )
    return str(matching_paths[0])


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


def ensure_disjoint_datasets(datasets: Iterable[DatasetBundle]) -> None:
    from .split_audit import ensure_separate_boundaries

    datasets = list(datasets)
    _ensure_unique_accounts_across_datasets(datasets)
    ensure_separate_boundaries([list(dataset.accounts) for dataset in datasets])


def _ensure_unique_accounts_across_datasets(datasets: list[DatasetBundle]) -> None:
    seen_account_ids: dict[str, str] = {}
    for dataset in datasets:
        for account in dataset.accounts:
            previous_source = seen_account_ids.get(account.account_id)
            if previous_source is not None:
                raise DatasetValidationError(
                    f"Duplicate normalized account id {account.account_id!r} found in "
                    f"{previous_source} and {dataset.source_path}."
                )
            seen_account_ids[account.account_id] = dataset.source_path


def _language_directory_name(lang: str) -> str:
    try:
        return LANGUAGE_DIRECTORY_NAMES[lang]
    except KeyError as exc:
        raise DatasetValidationError(
            f"Unsupported language {lang!r}; expected one of {sorted(LANGUAGE_DIRECTORY_NAMES)}."
        ) from exc


def _combine_labeled_sources(
    sources: tuple[LabeledDatasetSource, ...] | list[LabeledDatasetSource],
    *,
    data_root: Path,
    split: str,
    lang: str,
) -> DatasetBundle:
    if not sources:
        raise DatasetValidationError("Cannot combine an empty source list.")

    language_dir = _language_directory_name(lang)
    combined_accounts: list[AccountExample] = []
    combined_metadata = {
        "combined": True,
        "lang": lang,
        "split": split,
        "source_dataset_ids": [source.dataset.dataset_id for source in sources],
        "source_paths": [source.dataset.source_path for source in sources],
    }
    for source in sources:
        combined_accounts.extend(source.dataset.accounts)

    return DatasetBundle(
        dataset_id=_synthetic_combined_dataset_id(split=split, lang=lang),
        lang=lang,
        metadata=combined_metadata,
        accounts=tuple(combined_accounts),
        source_path=str(data_root / split / language_dir / "*"),
    )


def _build_grouped_validation_plan(
    sources: tuple[LabeledDatasetSource, ...] | list[LabeledDatasetSource],
    *,
    lang: str,
) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
    dataset_ids = tuple(source.dataset.dataset_id for source in sources)
    expected_ids = OFFICIAL_GROUPED_VALIDATION_IDS.get(lang)
    if expected_ids is None or dataset_ids != expected_ids:
        return None, ()

    fold_ids: list[int] = []
    for fold_index, source in enumerate(sources):
        fold_ids.extend([fold_index] * len(source.dataset.accounts))
    return tuple(fold_ids), dataset_ids


def _synthetic_combined_dataset_id(*, split: str, lang: str) -> int:
    if split == "official":
        return 9101 if lang == "en" else 9102
    if split == "practice":
        return 9201 if lang == "en" else 9202
    return 9901 if lang == "en" else 9902
