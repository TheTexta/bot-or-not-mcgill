from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from bot_or_not.data import (
    AuxiliarySource, DatasetValidationError, discover_competition_language_data, load_dataset,
)
from bot_or_not.modeling import (
    _get_or_compute_oof_probabilities, _split_primary_accounts_for_selection, train_model_bundle,
)
from bot_or_not.schema import AccountExample, DatasetBundle, PostRecord, UserProfile
from bot_or_not.split_audit import (
    _within, alias_groups, audit, ensure_separate_boundaries, fingerprint, main, overlap,
)


def account(identity: str, text: str, label: int = 0) -> AccountExample:
    return AccountExample(
        identity, "en", UserProfile(identity, "synthetic-profile", "Synthetic", "", "", 1, 0.0),
        (PostRecord(f"{identity}-post", identity, text, "2024-01-01", "en"),), label,
    )


def bundle(accounts: list[AccountExample]) -> DatasetBundle:
    return DatasetBundle(999, "en", {}, tuple(accounts), "synthetic.json")


def test_fingerprints_ignore_identity_and_order_but_preserve_multiplicity_and_payload() -> None:
    original = account("original", "synthetic timeline")
    renamed = account("renamed", "synthetic timeline")
    assert fingerprint(original, "id") != fingerprint(renamed, "id")
    for kind in ("text", "full"):
        assert fingerprint(original, kind) == fingerprint(renamed, kind)
    repeated = replace(original, posts=original.posts * 2)
    assert fingerprint(original, "text") != fingerprint(repeated, "text")
    ordered = replace(original, posts=original.posts + account("other", "other synthetic text").posts)
    reversed_posts = replace(ordered, posts=tuple(reversed(ordered.posts)))
    for kind in ("text", "full"):
        assert fingerprint(ordered, kind) == fingerprint(reversed_posts, kind)
    changed_time = replace(original, posts=(replace(original.posts[0], created_at="2025-01-01"),))
    changed_profile = replace(original, profile=replace(original.profile, username="changed"))
    for changed in (changed_time, changed_profile):
        assert fingerprint(original, "text") == fingerprint(changed, "text")
        assert fingerprint(original, "full") != fingerprint(changed, "full")
    assert fingerprint(original, "text") != fingerprint(account("edit", "Synthetic timeline"), "text")


def test_multiset_overlap_with_intra_shard_repeats_and_label_conflicts() -> None:
    left = [account("a", "shared"), account("b", "shared"), account("c", "shared", 1)]
    right = [account("d", "shared"), account("e", "shared")]
    result = overlap(left, right, "text")
    assert result["matching_occurrences"] == 2  # not 1 distinct signature or 6 pairings
    assert result["shared_unique_signatures"] == 1
    assert result["label_conflicting_shared_signatures"] == 1
    assert _within(left, "text") == {
        "repeated_signatures": 1, "extra_occurrences": 2, "label_conflicting_signatures": 1,
    }
    with pytest.raises(ValueError, match="Conflicting labels"):
        alias_groups(left)


def test_alias_components_are_transitive_and_empty_timelines_are_conservative() -> None:
    accounts = [account("same-id", "first"), account("same-id", "second"), account("new-id", "second")]
    assert len(set(alias_groups(accounts))) == 1
    empty = [replace(account(str(index), str(index)), posts=()) for index in range(2)]
    assert len(set(alias_groups(empty))) == 1


def test_holdout_and_oof_keep_renamed_timeline_aliases_together(monkeypatch) -> None:
    accounts = [account(f"{index}-{alias}", f"timeline {index}", index % 2)
                for index in range(20) for alias in range(2)]
    labels = np.asarray([item.label for item in accounts])
    selection, selection_labels, holdout, _, summary = _split_primary_accounts_for_selection(
        accounts=accounts, labels=labels, n_splits=2, holdout_fraction=0.2,
    )
    assert summary["enabled"] is True
    assert len(holdout) == 8
    ensure_separate_boundaries([selection, holdout])
    fits = []
    predictions = []

    class RecordingEstimator:
        def fit(self, X, y):
            fits.append(list(X))
            return self

        def predict_proba(self, X):
            predictions.append(list(X))
            return np.tile([[0.5, 0.5]], (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *a, **kw: RecordingEstimator())
    _, folds = _get_or_compute_oof_probabilities(
        accounts=selection, labels=selection_labels, model_type="logistic", n_splits=2,
        probability_cache=None, auxiliary_accounts=None, auxiliary_labels=None,
        common_features_only=False, validation_fold_ids=None,
    )
    for fit, valid in zip(fits, predictions):
        ensure_separate_boundaries([fit, valid, holdout])
    groups = alias_groups(selection)
    assert all(len(set(folds[np.asarray(groups) == group])) == 1 for group in set(groups))


def test_impossible_grouped_holdout_and_cv_fail_clearly(monkeypatch) -> None:
    accounts = [account(f"{label}-{alias}", f"timeline {label}", label)
                for label in (0, 1) for alias in range(4)]
    labels = np.asarray([item.label for item in accounts])
    with pytest.raises(ValueError, match="Cannot reserve requested alias-grouped holdout"):
        _split_primary_accounts_for_selection(accounts=accounts, labels=labels, n_splits=2, holdout_fraction=0.2)
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *a, **kw: pytest.fail("must fail before fit"))
    with pytest.raises(ValueError, match="Too few independent alias groups"):
        train_model_bundle(bundle(accounts), model_type="logistic", n_splits=2, primary_holdout_fraction=0)


def test_official_fold_boundaries_reject_cross_shard_alias_before_fitting(monkeypatch) -> None:
    accounts = [account("a", "alias", 1), account("b", "human zero"),
                account("renamed", "alias", 1), account("d", "human one")]
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *a, **kw: pytest.fail("must fail before fit"))
    with pytest.raises(DatasetValidationError, match="cross fixed dataset boundaries"):
        train_model_bundle(bundle(accounts), model_type="logistic", n_splits=2,
                           primary_holdout_fraction=0, validation_fold_ids=(0, 0, 1, 1),
                           validation_fold_dataset_ids=(1, 3))


def test_official_folds_allow_within_shard_aliases_without_moving_groups(monkeypatch) -> None:
    accounts = [account("a", "alias", 1), account("alias-a", "alias", 1), account("b", "human zero"),
                account("c", "bot one", 1), account("d", "human one")]
    fits = []

    class RecordingEstimator:
        def fit(self, X, y):
            fits.append({item.account_id for item in X})
            return self

        def predict_proba(self, X):
            return np.tile([[0.5, 0.5]], (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *a, **kw: RecordingEstimator())
    result = train_model_bundle(bundle(accounts), model_type="logistic", n_splits=2,
                                primary_holdout_fraction=0, validation_fold_ids=(0, 0, 0, 1, 1),
                                validation_fold_dataset_ids=(1, 3))
    assert fits[:2] == [{"c", "d"}, {"a", "alias-a", "b"}]
    assert result.metric_summary["validation_strategy"] == "grouped_official"
    assert result.metric_summary["selected_cv"]["evaluation_scope"] == "oof_selection"


def test_auxiliary_renamed_alias_cannot_bypass_selection_or_holdout_boundary(monkeypatch) -> None:
    primary = [account(str(index), f"timeline {index}", index % 2) for index in range(20)]
    auxiliary = AuxiliarySource("synthetic", bundle([account("renamed", "timeline 0")]), "aux.json", "aux.txt")
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *a, **kw: pytest.fail("must fail before fit"))
    with pytest.raises(DatasetValidationError, match="cross fixed dataset boundaries"):
        train_model_bundle(bundle(primary), model_type="logistic", n_splits=2, auxiliary_sources=(auxiliary,))


def write_source(root: Path, split: str, dataset_id: int, accounts: list[AccountExample]) -> Path:
    directory = root / split / "english"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"dataset.posts&users.{dataset_id}.json"
    users, posts = [], []
    for item in accounts:
        users.append({"id": item.account_id, "username": item.profile.username, "name": item.profile.name,
                      "description": "", "location": "", "tweet_count": len(item.posts), "z_score": 0.0})
        for post in item.posts:
            posts.append({"id": post.post_id, "author_id": item.account_id, "text": post.text,
                          "created_at": post.created_at, "lang": post.lang, "extra": {"retained": True}})
    path.write_text(json.dumps({"id": dataset_id, "lang": "en", "metadata": {}, "users": users, "posts": posts}), encoding="utf-8")
    path.with_name(f"dataset.bots.{dataset_id}.txt").write_text(
        "\n".join(item.account_id for item in accounts if item.label == 1) + "\n", encoding="utf-8",
    )
    return path


def test_cli_audit_checksums_conflicts_and_sanitized_cross_shard_multisets(tmp_path, monkeypatch, capsys) -> None:
    original = write_source(tmp_path, "official", 1, [account("private-a", "private text", 1), account("private-b", "private text", 1)])
    write_source(tmp_path, "official", 3, [account("private-c", "private text", 1)])
    practice = write_source(tmp_path, "practice", 30, [account("private-d", "private text", 1), account("private-e", "private text", 1)])
    report = audit(tmp_path, ("en",))
    en = report["languages"]["en"]
    assert en["practice_against_official"]["text"]["matching_occurrences"] == 2
    assert en["practice_against_official"]["full"]["matching_occurrences"] == 2
    assert en["practice_against_official"]["id"]["matching_occurrences"] == 0
    assert en["within_split"]["official"]["text"]["extra_occurrences"] == 2
    assert en["files"][0]["dataset_sha256"] == sha256(original.read_bytes()).hexdigest()
    assert len(en["files"][0]["labels_sha256"]) == 64
    assert en["shard_pairs"][0]["overlap"]["text"]["matching_occurrences"] == 1
    loaded = load_dataset(practice)
    assert loaded.accounts[0].posts[0].raw["extra"] == {"retained": True}
    changed_post = replace(loaded.accounts[0].posts[0], raw={**loaded.accounts[0].posts[0].raw, "extra": False})
    assert fingerprint(loaded.accounts[0], "full") != fingerprint(replace(loaded.accounts[0], posts=(changed_post,)), "full")
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["split_audit", "--data-root", str(tmp_path), "--lang", "en", "--output", str(output)])
    main()
    stdout = capsys.readouterr().out
    assert json.loads(stdout) == report == json.loads(output.read_text())
    assert "private text" not in stdout and "private-a" not in stdout and "synthetic-profile" not in stdout
    with pytest.raises(DatasetValidationError, match="cross fixed dataset boundaries"):
        discover_competition_language_data(tmp_path, lang="en")


def test_audit_reports_conflicting_renamed_labels_without_hiding_diagnostics(tmp_path) -> None:
    write_source(tmp_path, "official", 1, [account("bot", "shared", 1), account("human", "shared")])
    write_source(tmp_path, "practice", 30, [account("new-bot", "shared", 1)])
    en = audit(tmp_path, ("en",))["languages"]["en"]
    assert en["within_split"]["official"]["text"]["label_conflicting_signatures"] == 1
    assert en["practice_against_official"]["text"]["label_conflicting_shared_signatures"] == 1
