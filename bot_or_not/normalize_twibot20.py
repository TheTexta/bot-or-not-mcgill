from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np

from .io_utils import print_json, write_detection_file, write_json_file

DEFAULT_PLACEHOLDER_CREATED_AT = "1970-01-01T00:00:00.000Z"
DEFAULT_SOURCE_NAME = "twibot20-en"
DEFAULT_SOURCE_URL = "https://github.com/BunsenFeng/TwiBot-20"
DEFAULT_SOURCE_LICENSE = "MIT"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize raw TwiBot-20 account records into the competition-style schema."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Path to a raw TwiBot-20 JSON split. Repeat for multiple input files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where normalized dataset, labels, and dataset card will be written.",
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        required=True,
        help="Integer dataset id to embed in the normalized competition-style payload.",
    )
    parser.add_argument(
        "--lang",
        default="en",
        choices=("en",),
        help="Language tag to write into the normalized dataset.",
    )
    parser.add_argument(
        "--source-name",
        default=DEFAULT_SOURCE_NAME,
        help="Prefix used for normalized ids and dataset naming.",
    )
    parser.add_argument(
        "--source-version",
        default="manual-export",
        help="Version string recorded in the dataset card metadata.",
    )
    parser.add_argument(
        "--source-url",
        default=DEFAULT_SOURCE_URL,
        help="Upstream source URL recorded in the dataset card metadata.",
    )
    parser.add_argument(
        "--source-license",
        default=DEFAULT_SOURCE_LICENSE,
        help="License string recorded in the dataset card metadata.",
    )
    parser.add_argument(
        "--labels-json",
        help="Optional JSON file mapping raw TwiBot-20 account ids to 0/1 labels when records do not contain a 'label' field.",
    )
    return parser


def normalize_twibot20_records(
    records: list[dict[str, object]],
    *,
    dataset_id: int,
    lang: str = "en",
    source_name: str = DEFAULT_SOURCE_NAME,
    source_version: str = "manual-export",
    source_url: str = DEFAULT_SOURCE_URL,
    source_license: str = DEFAULT_SOURCE_LICENSE,
    source_files: list[str] | None = None,
    labels_by_account_id: Mapping[str, int] | None = None,
) -> tuple[dict[str, object], list[str], dict[str, object]]:
    users: list[dict[str, object]] = []
    posts: list[dict[str, object]] = []
    bot_ids: list[str] = []
    seen_account_ids: set[str] = set()
    observed_domains: set[str] = set()
    uses_placeholder_timestamps = False

    for record_index, record in enumerate(records):
        raw_account_id = _resolve_raw_account_id(record, record_index)
        normalized_account_id = f"{source_name}:{raw_account_id}"
        if normalized_account_id in seen_account_ids:
            raise ValueError(f"Duplicate raw account id {raw_account_id!r} in TwiBot-20 inputs.")
        seen_account_ids.add(normalized_account_id)

        raw_label = _resolve_label(record, raw_account_id, labels_by_account_id)
        if raw_label not in (0, 1):
            raise ValueError(
                f"TwiBot-20 record {raw_account_id!r} has unsupported label {raw_label!r}; expected 0 or 1."
            )

        profile = record.get("profile")
        if profile is None:
            profile = {}
        if not isinstance(profile, dict):
            raise ValueError(f"TwiBot-20 record {raw_account_id!r} has a non-object profile field.")

        raw_tweets = record.get("tweet")
        if raw_tweets is None:
            raw_tweets = []
        if not isinstance(raw_tweets, list):
            raise ValueError(f"TwiBot-20 record {raw_account_id!r} has a non-list tweet field.")

        for domain in _coerce_domains(record.get("domain")):
            observed_domains.add(domain)

        for post_index, raw_post in enumerate(raw_tweets):
            normalized_post, used_placeholder_timestamp = _normalize_post(
                raw_post=raw_post,
                raw_account_id=raw_account_id,
                normalized_account_id=normalized_account_id,
                post_index=post_index,
                lang=lang,
                source_name=source_name,
            )
            uses_placeholder_timestamps = uses_placeholder_timestamps or used_placeholder_timestamp
            posts.append(normalized_post)

        users.append(
            {
                "id": normalized_account_id,
                "tweet_count": len(raw_tweets),
                "z_score": 0.0,
                "username": _clean_text(profile.get("screen_name") or profile.get("username")),
                "name": _clean_text(profile.get("name")),
                "description": _clean_text(profile.get("description")),
                "location": _clean_text(profile.get("location")),
            }
        )
        if raw_label == 1:
            bot_ids.append(normalized_account_id)

    _apply_z_scores(users)
    metadata = {
        "source_name": source_name,
        "source_url": source_url,
        "source_version": source_version,
        "source_license": source_license,
        "normalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_inputs": list(source_files or []),
        "domains": sorted(observed_domains),
        "normalization": {
            "id_prefix": source_name,
            "language": lang,
            "graph_neighbors_ignored": True,
            "placeholder_timestamps_used": uses_placeholder_timestamps,
            "tweet_count_derived_from_posts": True,
            "z_score_derived_from_normalized_tweet_counts": True,
        },
        "filtering_assumptions": [
            "Inputs are already an English-only slice or source-provided English subset.",
            "When raw TwiBot-20 posts omit timestamps, normalized posts use a constant placeholder created_at value.",
            "Graph neighbor information is ignored for this v1 account-level integration.",
        ],
    }
    payload = {
        "id": dataset_id,
        "lang": lang,
        "metadata": metadata,
        "posts": posts,
        "users": users,
    }
    dataset_card = {
        "name": source_name,
        "dataset_id": dataset_id,
        "lang": lang,
        "source_url": source_url,
        "source_version": source_version,
        "source_license": source_license,
        "provenance": "Normalized from raw TwiBot-20 JSON account artefacts.",
        "normalized_at_utc": metadata["normalized_at_utc"],
        "raw_inputs": metadata["raw_inputs"],
        "filtering_assumptions": metadata["filtering_assumptions"],
        "normalization": metadata["normalization"],
        "record_counts": {
            "accounts": len(users),
            "posts": len(posts),
            "bots": len(bot_ids),
            "humans": len(users) - len(bot_ids),
        },
    }
    return payload, bot_ids, dataset_card


def write_normalized_twibot20_dataset(
    *,
    payload: dict[str, object],
    bot_ids: list[str],
    dataset_card: dict[str, object],
    output_dir: str | Path,
    source_name: str = DEFAULT_SOURCE_NAME,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    dataset_path = destination / f"dataset.posts&users.{source_name}.json"
    labels_path = destination / f"dataset.bots.{source_name}.txt"
    dataset_card_path = destination / f"dataset-card.{source_name}.json"

    write_json_file(payload, dataset_path)
    write_detection_file(bot_ids, labels_path)
    card_with_outputs = {
        **dataset_card,
        "normalized_outputs": {
            "dataset_json": str(dataset_path),
            "labels": str(labels_path),
            "dataset_card": str(dataset_card_path),
        },
    }
    write_json_file(card_with_outputs, dataset_card_path)
    return {
        "dataset_json": str(dataset_path),
        "labels": str(labels_path),
        "dataset_card": str(dataset_card_path),
    }


def main() -> None:
    args = build_parser().parse_args()
    labels_by_account_id = load_twibot20_labels_json(args.labels_json) if args.labels_json else None
    records = load_twibot20_records(args.input)
    payload, bot_ids, dataset_card = normalize_twibot20_records(
        records,
        dataset_id=args.dataset_id,
        lang=args.lang,
        source_name=args.source_name,
        source_version=args.source_version,
        source_url=args.source_url,
        source_license=args.source_license,
        source_files=[str(Path(path)) for path in args.input],
        labels_by_account_id=labels_by_account_id,
    )
    written_files = write_normalized_twibot20_dataset(
        payload=payload,
        bot_ids=bot_ids,
        dataset_card=dataset_card,
        output_dir=args.output_dir,
        source_name=args.source_name,
    )
    print_json(
        {
            "dataset_id": args.dataset_id,
            "lang": args.lang,
            "source_name": args.source_name,
            "record_counts": dataset_card["record_counts"],
            "written_files": written_files,
        }
    )


def load_twibot20_records(paths: list[str] | list[Path]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path_value in paths:
        path = Path(path_value)
        blob = json.loads(path.read_text(encoding="utf-8"))
        records.extend(_coerce_record_list(blob, path))
    return records


def load_twibot20_labels_json(path: str | Path) -> dict[str, int]:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        raise ValueError(f"{path} must contain a JSON object mapping raw account ids to 0/1 labels.")
    labels: dict[str, int] = {}
    for raw_account_id, raw_label in blob.items():
        labels[str(raw_account_id).strip()] = _parse_label(raw_label)
    return labels


def _apply_z_scores(users: list[dict[str, object]]) -> None:
    tweet_counts = np.asarray([int(user["tweet_count"]) for user in users], dtype=float)
    if tweet_counts.size == 0:
        return
    count_std = float(np.std(tweet_counts))
    if np.isclose(count_std, 0.0):
        z_scores = np.zeros(tweet_counts.size, dtype=float)
    else:
        z_scores = (tweet_counts - float(np.mean(tweet_counts))) / count_std
    for user, z_score in zip(users, z_scores):
        user["z_score"] = float(z_score)


def _coerce_record_list(blob: object, path: Path) -> list[dict[str, object]]:
    if not isinstance(blob, list):
        raise ValueError(f"{path} must contain a JSON list of TwiBot-20 account records.")
    if not all(isinstance(item, dict) for item in blob):
        raise ValueError(f"{path} contains a non-object TwiBot-20 record.")
    return [dict(item) for item in blob]


def _resolve_raw_account_id(record: Mapping[str, object], record_index: int) -> str:
    profile = record.get("profile")
    profile_id = None
    if isinstance(profile, dict):
        profile_id = profile.get("id") or profile.get("id_str")
    raw_account_id = _clean_text(record.get("ID") or record.get("id") or profile_id)
    if not raw_account_id:
        raise ValueError(f"TwiBot-20 record at index {record_index} is missing an account id.")
    return raw_account_id


def _resolve_label(
    record: Mapping[str, object],
    raw_account_id: str,
    labels_by_account_id: Mapping[str, int] | None,
) -> int:
    if "label" in record:
        return _parse_label(record["label"])
    if labels_by_account_id is not None and raw_account_id in labels_by_account_id:
        return int(labels_by_account_id[raw_account_id])
    raise ValueError(
        f"TwiBot-20 record {raw_account_id!r} is missing a label; provide raw records with labels or --labels-json."
    )


def _parse_label(raw_label: object) -> int:
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, np.integer)):
        if raw_label in (0, 1):
            return int(raw_label)
        raise ValueError(f"Unsupported TwiBot-20 label value {raw_label!r}.")

    cleaned = str(raw_label).strip()
    if cleaned in {"0", "False", "false", "human"}:
        return 0
    if cleaned in {"1", "True", "true", "bot"}:
        return 1
    raise ValueError(f"Unsupported TwiBot-20 label value {raw_label!r}.")


def _normalize_post(
    *,
    raw_post: object,
    raw_account_id: str,
    normalized_account_id: str,
    post_index: int,
    lang: str,
    source_name: str,
) -> tuple[dict[str, object], bool]:
    if isinstance(raw_post, dict):
        text = _clean_post_text(raw_post.get("full_text") or raw_post.get("text"))
        created_at = _normalize_created_at(raw_post.get("created_at"))
        used_placeholder_timestamp = created_at is None
        if used_placeholder_timestamp:
            created_at = DEFAULT_PLACEHOLDER_CREATED_AT
        raw_post_id = _clean_text(raw_post.get("id") or raw_post.get("id_str")) or f"{raw_account_id}-{post_index}"
        post_lang = _clean_text(raw_post.get("lang")) or lang
    else:
        text = _clean_post_text(raw_post)
        created_at = DEFAULT_PLACEHOLDER_CREATED_AT
        used_placeholder_timestamp = True
        raw_post_id = f"{raw_account_id}-{post_index}"
        post_lang = lang

    return (
        {
            "text": text,
            "created_at": created_at,
            "id": f"{source_name}:post:{raw_post_id}",
            "author_id": normalized_account_id,
            "lang": post_lang,
        },
        used_placeholder_timestamp,
    )


def _normalize_created_at(raw_created_at: object) -> str | None:
    cleaned = _clean_text(raw_created_at)
    if not cleaned:
        return None
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        except ValueError:
            continue
    return None


def _coerce_domains(raw_domains: object) -> list[str]:
    if raw_domains is None:
        return []
    if isinstance(raw_domains, list):
        return [domain for domain in (_clean_text(item) for item in raw_domains) if domain]
    cleaned = _clean_text(raw_domains)
    return [cleaned] if cleaned else []


def _clean_post_text(raw_value: object) -> str:
    return str(raw_value or "").replace("\r\n", "\n").rstrip("\n")


def _clean_text(raw_value: object) -> str:
    cleaned = str(raw_value or "").strip()
    if cleaned in {"None", "null", "nan"}:
        return ""
    return cleaned


if __name__ == "__main__":
    main()
