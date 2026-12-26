"""Exact-content diagnostics. No model work, network access, or account output."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .schema import AccountExample

POLICY = {
    "version": "exact-account-alias-v1",
    "id": "String-normalized account ID (no account IDs emitted).",
    "text": "SHA256 of sorted complete post text list; multiplicity retained; no normalization.",
    "full": "SHA256 of user fields except id and sorted canonical posts except id/author_id.",
    "grouping": "Transitive union of equal account IDs or exact text timelines (including empty timelines).",
    "near_duplicates": "Not detected: paraphrases, partial reuse, edits, case/whitespace changes. Independent evaluation requires a separately frozen near-duplicate/source review policy.",
    "matching": "Multiset intersection: sum of minimum occurrence counts per signature.",
}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def fingerprint(account: AccountExample, kind: str) -> str:
    if kind == "id":
        value = str(account.account_id)
    elif kind == "text":
        value = sorted(post.text for post in account.posts)
    elif kind == "full":
        user = account.profile.raw or {
            "username": account.profile.username, "name": account.profile.name,
            "description": account.profile.description, "location": account.profile.location,
            "tweet_count": account.profile.tweet_count, "z_score": account.profile.z_score,
        }
        posts = [post.raw or {"text": post.text, "created_at": post.created_at, "lang": post.lang}
                 for post in account.posts]
        value = {
            "user": {key: val for key, val in user.items() if key != "id"},
            "posts": sorted(_canonical({key: val for key, val in post.items()
                                        if key not in {"id", "author_id"}}) for post in posts),
        }
    else:
        raise ValueError("Unknown fingerprint kind.")
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def alias_groups(accounts: list[AccountExample]) -> list[int]:
    """Stable component IDs; labels never affect identity, but conflicts fail closed."""
    parents = list(range(len(accounts)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for index, account in enumerate(accounts):
        for kind in ("id", "text"):
            key = (kind, fingerprint(account, kind))
            if key in seen:
                parents[root(index)] = root(seen[key])
            else:
                seen[key] = index
    groups = [root(index) for index in range(len(accounts))]
    labels: dict[int, set[int]] = defaultdict(set)
    for group, account in zip(groups, accounts):
        if account.label is not None:
            labels[group].add(account.label)
    if any(len(values) > 1 for values in labels.values()):
        raise ValueError("Conflicting labels within exact account/timeline alias groups; resolve before splitting.")
    return groups


def ensure_separate_boundaries(boundaries: list[list[AccountExample]]) -> None:
    """Do not move aliases across immutable official/external/auxiliary boundaries."""
    from .data import DatasetValidationError

    accounts = [account for boundary in boundaries for account in boundary]
    try:
        groups = alias_groups(accounts)
    except ValueError as exc:
        raise DatasetValidationError(str(exc)) from exc
    owners: dict[int, int] = {}
    offset = 0
    for boundary_index, boundary in enumerate(boundaries):
        for group in groups[offset:offset + len(boundary)]:
            if group in owners and owners[group] != boundary_index:
                raise DatasetValidationError(
                    "Exact account/timeline aliases cross fixed dataset boundaries; "
                    "cannot claim disjoint evaluation. Run python -m bot_or_not.split_audit; "
                    "resolve the boundary explicitly rather than silently dropping or moving records."
                )
            owners[group] = boundary_index
        offset += len(boundary)


def overlap(left: list[AccountExample], right: list[AccountExample], kind: str) -> dict[str, int]:
    a = Counter(fingerprint(account, kind) for account in left)
    b = Counter(fingerprint(account, kind) for account in right)
    left_labels: dict[str, set[int]] = defaultdict(set)
    right_labels: dict[str, set[int]] = defaultdict(set)
    for accounts, labels in ((left, left_labels), (right, right_labels)):
        for account in accounts:
            if account.label is not None:
                labels[fingerprint(account, kind)].add(account.label)
    shared = a.keys() & b.keys()
    return {
        "left_accounts": len(left), "right_accounts": len(right),
        "left_unique_signatures": len(a), "right_unique_signatures": len(b),
        "matching_occurrences": sum((a & b).values()),
        "shared_unique_signatures": len(shared),
        "label_conflicting_shared_signatures": sum(
            len(left_labels[key] | right_labels[key]) > 1 for key in shared
        ),
    }


def _within(accounts: list[AccountExample], kind: str) -> dict[str, int]:
    counts = Counter(fingerprint(account, kind) for account in accounts)
    labels: dict[str, set[int]] = defaultdict(set)
    for account in accounts:
        if account.label is not None:
            labels[fingerprint(account, kind)].add(account.label)
    return {"repeated_signatures": sum(count > 1 for count in counts.values()),
            "extra_occurrences": sum(count - 1 for count in counts.values()),
            "label_conflicting_signatures": sum(len(values) > 1 for values in labels.values())}


def audit(data_root: str | Path, languages: tuple[str, ...] = ("en", "fr")) -> dict[str, object]:
    from .data import DatasetValidationError, discover_split_sources

    results = {}
    for lang in languages:
        sources = {split: discover_split_sources(data_root, split=split, lang=lang)
                   for split in ("official", "practice")}
        if any(not values for values in sources.values()):
            raise DatasetValidationError("Audit requires at least one labeled official and practice source per requested language.")
        combined = {split: [account for source in values for account in source.dataset.accounts]
                    for split, values in sources.items()}
        files = []
        for split, values in sources.items():
            for source in values:
                accounts = list(source.dataset.accounts)
                files.append({
                    "split": split, "dataset_id": source.dataset.dataset_id,
                    "dataset_json": Path(source.dataset_json).relative_to(data_root).as_posix(),
                    "labels_path": Path(source.labels_path).relative_to(data_root).as_posix(),
                    "dataset_sha256": sha256(Path(source.dataset_json).read_bytes()).hexdigest(),
                    "labels_sha256": sha256(Path(source.labels_path).read_bytes()).hexdigest(),
                    "accounts": len(accounts), "bots": sum(a.label == 1 for a in accounts),
                    "humans": sum(a.label == 0 for a in accounts),
                    "within_shard": {kind: _within(accounts, kind) for kind in ("id", "text", "full")},
                })
        pairs = []
        all_sources = [source for values in sources.values() for source in values]
        for index, left in enumerate(all_sources):
            for right in all_sources[index + 1:]:
                pairs.append({"left_dataset_id": left.dataset.dataset_id,
                              "right_dataset_id": right.dataset.dataset_id,
                              "overlap": {kind: overlap(list(left.dataset.accounts), list(right.dataset.accounts), kind)
                                          for kind in ("id", "text", "full")}})
        practice_overlap = {kind: overlap(combined["practice"], combined["official"], kind)
                            for kind in ("id", "text", "full")}
        results[lang] = {
            "files": files, "shard_pairs": pairs,
            "practice_scope": "overlapping_practice_evaluation" if any(
                result["matching_occurrences"] for result in practice_overlap.values()
            ) else "exact_disjoint_practice_only_independence_unverified",
            "within_split": {split: {kind: _within(accounts, kind) for kind in ("id", "text", "full")}
                             for split, accounts in combined.items()},
            "practice_against_official": practice_overlap,
        }
    return {"schema_version": 1, "scope": "Current local labeled official/practice bytes only; not historical run reconstruction or performance reproduction.",
            "policy": POLICY, "languages": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--lang", choices=("en", "fr", "both"), default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.data_root, ("en", "fr") if args.lang == "both" else (args.lang,))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")


if __name__ == "__main__":
    main()
