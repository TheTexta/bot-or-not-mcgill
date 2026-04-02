from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np

from .io_utils import print_json, write_detection_file, write_json_file

DEFAULT_PLACEHOLDER_CREATED_AT = "1970-01-01T00:00:00.000Z"
DEFAULT_SOURCE_NAME = "pan19-en"
DEFAULT_SOURCE_URL = "https://zenodo.org/records/3692340"
DEFAULT_SOURCE_LICENSE = "Unspecified on Zenodo record"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize PAN 2019 English author-profiling data into the competition-style schema."
    )
    parser.add_argument(
        "--input-zip",
        required=True,
        help="Path to the PAN 2019 training zip downloaded from the official Zenodo record.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where normalized dataset, labels, and dataset card will be written.",
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=2019,
        help="Integer dataset id to embed in the normalized competition-style payload.",
    )
    parser.add_argument(
        "--lang",
        default="en",
        choices=("en",),
        help="Language slice to normalize. v1 supports English only.",
    )
    parser.add_argument(
        "--source-name",
        default=DEFAULT_SOURCE_NAME,
        help="Prefix used for normalized ids and dataset naming.",
    )
    parser.add_argument(
        "--source-version",
        default="training-2019-02-18",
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
    return parser


def normalize_pan19_zip(
    zip_path: str | Path,
    *,
    dataset_id: int = 2019,
    lang: str = "en",
    source_name: str = DEFAULT_SOURCE_NAME,
    source_version: str = "training-2019-02-18",
    source_url: str = DEFAULT_SOURCE_URL,
    source_license: str = DEFAULT_SOURCE_LICENSE,
) -> tuple[dict[str, object], list[str], dict[str, object]]:
    path = Path(zip_path)
    with ZipFile(path) as archive:
        language_prefix = _resolve_language_prefix(archive, lang)
        labels_by_author = _load_truth_labels(archive, language_prefix)
        xml_entries = sorted(
            entry
            for entry in archive.namelist()
            if entry.startswith(language_prefix) and entry.endswith(".xml")
        )

        users: list[dict[str, object]] = []
        posts: list[dict[str, object]] = []
        bot_ids: list[str] = []

        for xml_entry in xml_entries:
            raw_author_id = Path(xml_entry).stem
            if raw_author_id not in labels_by_author:
                continue
            normalized_author_id = f"{source_name}:{raw_author_id}"
            tweet_texts = _read_pan19_tweets(archive, xml_entry)
            for post_index, tweet_text in enumerate(tweet_texts):
                posts.append(
                    {
                        "text": tweet_text,
                        "created_at": DEFAULT_PLACEHOLDER_CREATED_AT,
                        "id": f"{source_name}:post:{raw_author_id}-{post_index}",
                        "author_id": normalized_author_id,
                        "lang": lang,
                    }
                )

            users.append(
                {
                    "id": normalized_author_id,
                    "tweet_count": len(tweet_texts),
                    "z_score": 0.0,
                    "username": raw_author_id,
                    "name": "",
                    "description": "",
                    "location": "",
                }
            )
            if labels_by_author[raw_author_id] == 1:
                bot_ids.append(normalized_author_id)

    _apply_z_scores(users)
    normalized_at_utc = datetime.now(timezone.utc).isoformat()
    metadata = {
        "source_name": source_name,
        "source_url": source_url,
        "source_version": source_version,
        "source_license": source_license,
        "normalized_at_utc": normalized_at_utc,
        "raw_inputs": [str(path)],
        "normalization": {
            "id_prefix": source_name,
            "language": lang,
            "profile_metadata_missing_in_source": True,
            "placeholder_timestamps_used": True,
            "tweet_count_derived_from_posts": True,
            "z_score_derived_from_normalized_tweet_counts": True,
        },
        "filtering_assumptions": [
            "Source is the official PAN 2019 English author-profiling training archive.",
            "PAN 2019 does not provide per-tweet timestamps in this archive, so normalized posts use a constant placeholder created_at value.",
            "PAN 2019 does not provide profile metadata, so username is set to the raw author id and name/description/location are empty strings.",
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
        "provenance": "Normalized from the official PAN 2019 English author-profiling training archive.",
        "normalized_at_utc": normalized_at_utc,
        "raw_inputs": [str(path)],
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


def write_normalized_pan19_dataset(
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
    payload, bot_ids, dataset_card = normalize_pan19_zip(
        args.input_zip,
        dataset_id=args.dataset_id,
        lang=args.lang,
        source_name=args.source_name,
        source_version=args.source_version,
        source_url=args.source_url,
        source_license=args.source_license,
    )
    written_files = write_normalized_pan19_dataset(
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


def _resolve_language_prefix(archive: ZipFile, lang: str) -> str:
    suffix = f"/{lang}/"
    for entry in archive.namelist():
        if entry.endswith(suffix):
            return entry
    for entry in archive.namelist():
        marker = f"/{lang}/"
        if marker in entry:
            return entry.split(marker, 1)[0] + marker
    raise ValueError(f"Could not find language directory {lang!r} in PAN 2019 archive.")


def _load_truth_labels(archive: ZipFile, language_prefix: str) -> dict[str, int]:
    truth_candidates = [
        entry for entry in archive.namelist() if entry.startswith(language_prefix) and entry.endswith("truth.txt")
    ]
    if not truth_candidates:
        raise ValueError(f"Could not find truth.txt under {language_prefix!r} in PAN 2019 archive.")
    truth_entry = sorted(truth_candidates)[0]
    with archive.open(truth_entry) as handle:
        lines = handle.read().decode("utf-8").splitlines()

    labels: dict[str, int] = {}
    for line in lines:
        if not line.strip():
            continue
        parts = line.split(":::")
        if len(parts) < 2:
            raise ValueError(f"Malformed PAN 2019 truth line: {line!r}")
        author_id = parts[0].strip()
        author_type = parts[1].strip().lower()
        if author_type == "bot":
            labels[author_id] = 1
        elif author_type == "human":
            labels[author_id] = 0
        else:
            raise ValueError(f"Unsupported PAN 2019 author type {author_type!r} in line {line!r}")
    return labels


def _read_pan19_tweets(archive: ZipFile, xml_entry: str) -> list[str]:
    with archive.open(xml_entry) as handle:
        root = ElementTree.fromstring(handle.read())
    tweets = []
    for document in root.findall("./documents/document"):
        tweets.append((document.text or "").replace("\r\n", "\n").rstrip("\n"))
    return tweets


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


if __name__ == "__main__":
    main()
