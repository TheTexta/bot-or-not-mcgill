from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from bot_or_not.data import AuxiliarySource, CompetitionLanguageData, LabeledDatasetSource
from bot_or_not.io_utils import load_model_bundle, save_model_bundle
from bot_or_not.modeling import (
    SELECTION_RULE_VERSION,
    ValidationSelectionPlan,
    _split_primary_accounts_for_selection,
    cross_validate_accounts,
    select_best_candidate,
    train_model_bundle,
)
from bot_or_not.schema import AccountExample, DatasetBundle, ModelBundle, PostRecord, UserProfile


def test_select_best_candidate_prefers_higher_utility() -> None:
    candidate_summaries = {
        "logistic": _candidate_summary("logistic", utility=10, fp=2, threshold=0.3),
        "histgb": _candidate_summary("histgb", utility=12, fp=4, threshold=0.6),
    }

    assert select_best_candidate(candidate_summaries) == "histgb"


def test_select_best_candidate_breaks_ties_by_fp_then_threshold_then_histgb() -> None:
    lower_fp = {
        "logistic": _candidate_summary("logistic", utility=20, fp=3, threshold=0.4),
        "histgb": _candidate_summary("histgb", utility=20, fp=1, threshold=0.2),
    }
    assert select_best_candidate(lower_fp) == "histgb"

    higher_threshold = {
        "logistic": _candidate_summary("logistic", utility=20, fp=2, threshold=0.4),
        "histgb": _candidate_summary("histgb", utility=20, fp=2, threshold=0.7),
    }
    assert select_best_candidate(higher_threshold) == "histgb"

    histgb_tiebreak = {
        "logistic": _candidate_summary("logistic", utility=20, fp=2, threshold=0.5),
        "histgb": _candidate_summary("histgb", utility=20, fp=2, threshold=0.5),
    }
    assert select_best_candidate(histgb_tiebreak) == "histgb"


def test_model_bundle_round_trip_preserves_selection_metadata(tmp_path: Path) -> None:
    bundle = ModelBundle(
        lang="en",
        selected_model_type="histgb",
        feature_version="v1",
        estimator={"kind": "dummy"},
        threshold=0.45,
        training_dataset_ids=(30,),
        metric_summary={"selected_cv": _candidate_summary("histgb", utility=84, fp=4, threshold=0.45)},
        candidate_summaries={
            "logistic": _candidate_summary("logistic", utility=-12, fp=10, threshold=0.33),
            "histgb": _candidate_summary("histgb", utility=84, fp=4, threshold=0.45),
        },
        selection_rule_version=SELECTION_RULE_VERSION,
        created_at_utc="2026-03-28T00:00:00+00:00",
    )
    path = tmp_path / "bundle.joblib"

    save_model_bundle(bundle, path)
    loaded = load_model_bundle(path)

    assert loaded.selected_model_type == "histgb"
    assert loaded.model_type == "histgb"
    assert set(loaded.candidate_summaries) == {"logistic", "histgb"}
    assert loaded.selection_rule_version == SELECTION_RULE_VERSION


def test_train_model_bundle_uses_auxiliary_accounts_only_for_fit(monkeypatch) -> None:
    primary_dataset = _make_dataset_bundle(
        dataset_id=30,
        source_path="primary.json",
        account_ids=("user-a", "user-b", "user-c", "user-d"),
        labels=(1, 0, 1, 0),
    )
    auxiliary_dataset = _make_dataset_bundle(
        dataset_id=1020,
        source_path="auxiliary.json",
        account_ids=("twibot20-en:aux-1", "twibot20-en:aux-2"),
        labels=(1, 0),
    )
    auxiliary_source = AuxiliarySource(
        name="twibot20-en",
        dataset=auxiliary_dataset,
        dataset_json="auxiliary.json",
        labels_path="auxiliary.txt",
    )

    class RecordingEstimator:
        fit_sizes: list[int] = []
        fit_account_ids: list[tuple[str, ...]] = []

        def fit(self, X, y):
            RecordingEstimator.fit_sizes.append(len(X))
            RecordingEstimator.fit_account_ids.append(tuple(sorted(account.account_id for account in X)))
            self.classes_ = np.asarray([0, 1], dtype=int)
            return self

        def predict_proba(self, X):
            return np.tile(np.asarray([[0.5, 0.5]], dtype=float), (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: RecordingEstimator())

    bundle = train_model_bundle(
        primary_dataset,
        model_type="logistic",
        n_splits=2,
        auxiliary_sources=(auxiliary_source,),
    )

    assert RecordingEstimator.fit_sizes == [4, 4, 6]
    assert all(
        {"twibot20-en:aux-1", "twibot20-en:aux-2"}.issubset(set(fit_ids))
        for fit_ids in RecordingEstimator.fit_account_ids[:2]
    )
    assert set(RecordingEstimator.fit_account_ids[-1]) == {
        "user-a",
        "user-b",
        "user-c",
        "user-d",
        "twibot20-en:aux-1",
        "twibot20-en:aux-2",
    }
    assert bundle.training_dataset_ids == (30, 1020)
    assert bundle.metric_summary["auxiliary_sources"][0]["name"] == "twibot20-en"
    assert bundle.metric_summary["primary_account_count"] == 4
    assert bundle.metric_summary["auxiliary_account_count"] == 2
    assert bundle.metric_summary["selected_holdout"] is None


def test_train_model_bundle_keeps_primary_holdout_out_of_model_selection_fit(monkeypatch) -> None:
    primary_dataset = _make_dataset_bundle(
        dataset_id=30,
        source_path="primary.json",
        account_ids=tuple(f"user-{index}" for index in range(10)),
        labels=(1, 0, 1, 0, 1, 0, 1, 0, 1, 0),
    )
    labels = np.asarray([account.label for account in primary_dataset.accounts], dtype=int)
    _, _, holdout_accounts, _, holdout_split = _split_primary_accounts_for_selection(
        accounts=list(primary_dataset.accounts),
        labels=labels,
        n_splits=2,
        holdout_fraction=0.2,
    )
    holdout_ids = {account.account_id for account in holdout_accounts}

    assert holdout_split["enabled"] is True
    assert holdout_ids

    class RecordingEstimator:
        fit_account_ids: list[tuple[str, ...]] = []

        def fit(self, X, y):
            RecordingEstimator.fit_account_ids.append(tuple(sorted(account.account_id for account in X)))
            self.classes_ = np.asarray([0, 1], dtype=int)
            return self

        def predict_proba(self, X):
            return np.tile(np.asarray([[0.5, 0.5]], dtype=float), (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: RecordingEstimator())

    bundle = train_model_bundle(
        primary_dataset,
        model_type="logistic",
        n_splits=2,
    )

    assert len(RecordingEstimator.fit_account_ids) == 4
    assert all(
        holdout_id not in fit_ids
        for fit_ids in RecordingEstimator.fit_account_ids[:-1]
        for holdout_id in holdout_ids
    )
    assert holdout_ids.issubset(set(RecordingEstimator.fit_account_ids[-1]))
    assert bundle.metric_summary["model_selection_account_count"] == 8
    assert bundle.metric_summary["holdout_account_count"] == 2
    assert bundle.metric_summary["selected_holdout"]["holdout_account_count"] == 2


def test_train_model_bundle_applies_auxiliary_weight(monkeypatch) -> None:
    primary_dataset = _make_dataset_bundle(
        dataset_id=30,
        source_path="primary.json",
        account_ids=("user-a", "user-b", "user-c", "user-d"),
        labels=(1, 0, 1, 0),
    )
    auxiliary_dataset = _make_dataset_bundle(
        dataset_id=1020,
        source_path="auxiliary.json",
        account_ids=tuple(f"aux-{index}" for index in range(10)),
        labels=(1, 0, 1, 0, 1, 0, 1, 0, 1, 0),
    )
    auxiliary_source = AuxiliarySource(
        name="pan19-en",
        dataset=auxiliary_dataset,
        dataset_json="auxiliary.json",
        labels_path="auxiliary.txt",
    )

    class RecordingEstimator:
        fit_sizes: list[int] = []

        def fit(self, X, y):
            RecordingEstimator.fit_sizes.append(len(X))
            self.classes_ = np.asarray([0, 1], dtype=int)
            return self

        def predict_proba(self, X):
            return np.tile(np.asarray([[0.5, 0.5]], dtype=float), (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: RecordingEstimator())

    bundle = train_model_bundle(
        primary_dataset,
        model_type="logistic",
        n_splits=2,
        auxiliary_sources=(auxiliary_source,),
        auxiliary_weight=0.5,
    )

    assert RecordingEstimator.fit_sizes == [7, 7, 9]
    assert bundle.metric_summary["auxiliary_account_count"] == 5
    assert bundle.metric_summary["auxiliary_policy"] == {
        "weight": 0.5,
        "common_features_only": False,
    }
    assert bundle.metric_summary["auxiliary_sampling"] == [
        {
            "source_name": "pan19-en",
            "input_account_count": 10,
            "effective_account_count": 5,
            "weight": 0.5,
        }
    ]


def test_train_model_bundle_uses_fixed_validation_fold_ids_for_grouped_selection(monkeypatch) -> None:
    primary_dataset = _make_dataset_bundle(
        dataset_id=9101,
        source_path="official-en-combined",
        account_ids=("user-a", "user-b", "user-c", "user-d", "user-e", "user-f"),
        labels=(1, 0, 1, 0, 1, 0),
    )
    validation_fold_ids = np.asarray([0, 0, 1, 1, 2, 2], dtype=int)

    class RecordingEstimator:
        fit_account_ids: list[tuple[str, ...]] = []

        def fit(self, X, y):
            RecordingEstimator.fit_account_ids.append(tuple(sorted(account.account_id for account in X)))
            self.classes_ = np.asarray([0, 1], dtype=int)
            return self

        def predict_proba(self, X):
            return np.tile(np.asarray([[0.5, 0.5]], dtype=float), (len(X), 1))

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: RecordingEstimator())

    bundle = train_model_bundle(
        primary_dataset,
        model_type="logistic",
        n_splits=5,
        primary_holdout_fraction=0.0,
        validation_fold_ids=validation_fold_ids,
        validation_fold_dataset_ids=(1, 3, 5),
        primary_training_dataset_ids=(1, 3, 5),
    )

    assert len(RecordingEstimator.fit_account_ids) == 4
    assert set(RecordingEstimator.fit_account_ids[0]) == {"user-c", "user-d", "user-e", "user-f"}
    assert set(RecordingEstimator.fit_account_ids[1]) == {"user-a", "user-b", "user-e", "user-f"}
    assert set(RecordingEstimator.fit_account_ids[2]) == {"user-a", "user-b", "user-c", "user-d"}
    assert set(RecordingEstimator.fit_account_ids[3]) == {
        "user-a",
        "user-b",
        "user-c",
        "user-d",
        "user-e",
        "user-f",
    }
    assert bundle.training_dataset_ids == (1, 3, 5)
    assert bundle.metric_summary["validation_strategy"] == "grouped_official"
    assert bundle.metric_summary["validation_fold_count"] == 3
    assert bundle.metric_summary["validation_fold_dataset_ids"] == [1, 3, 5]
    assert bundle.metric_summary["selected_holdout"] is None


def _candidate_summary(model_type: str, utility: int, fp: int, threshold: float) -> dict[str, object]:
    return {
        "model_type": model_type,
        "feature_version": "v1",
        "folds": 5,
        "threshold": threshold,
        "overall": {
            "utility": utility,
            "fp": fp,
        },
        "per_fold": [],
    }


@pytest.mark.parametrize("mode", ["random", "aliases", "official"])
@pytest.mark.parametrize("model_type", ["logistic", "auto"])
def test_selection_plan_preserves_fit_order_predictions_and_serialized_metadata(monkeypatch, mode, model_type) -> None:
    dataset = _make_dataset_bundle(
        dataset_id=30, source_path="primary.json",
        account_ids=tuple(f"user-{index}" for index in range(20)),
        labels=tuple(index % 2 for index in range(20)),
    )
    if mode == "aliases":
        dataset = replace(dataset, accounts=dataset.accounts + (dataset.accounts[0], dataset.accounts[1]))
    auxiliary = AuxiliarySource(
        name="aux", dataset=_make_dataset_bundle(
            dataset_id=100, source_path="aux.json", account_ids=("aux-0", "aux-1"), labels=(0, 1),
        ), dataset_json="aux.json", labels_path="aux.txt",
    )
    options = dict(n_splits=2, primary_training_dataset_ids=(1, 3))
    if mode == "official":
        options.update(
            primary_holdout_fraction=0.0,
            validation_fold_ids=[10] * 10 + [30] * 10,
            validation_fold_dataset_ids=[1, 3],
        )
    trace = []

    class RecordingEstimator:
        def fit(self, X, y):
            trace.append(("fit", tuple(account.account_id for account in X), tuple(y.tolist())))
            return self

        def predict_proba(self, X):
            trace.append(("predict", tuple(account.account_id for account in X)))
            probabilities = np.asarray([0.8 if account.label else 0.2 for account in X])
            return np.column_stack([1 - probabilities, probabilities])

    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: RecordingEstimator())
    legacy = train_model_bundle(dataset, model_type=model_type, auxiliary_sources=(auxiliary,), **options)
    legacy_trace = list(trace)
    trace.clear()
    plan = ValidationSelectionPlan.from_options(dataset.accounts, **options)
    planned = train_model_bundle(
        dataset, model_type=model_type, auxiliary_sources=(auxiliary,), selection_plan=plan,
    )
    assert trace == legacy_trace
    assert json.dumps(planned.metric_summary, sort_keys=True) == json.dumps(legacy.metric_summary, sort_keys=True)
    assert planned.candidate_summaries == legacy.candidate_summaries
    assert planned.threshold == legacy.threshold == (0.20000000000000004 if model_type == "auto" else 0.2)
    assert planned.selected_model_type == legacy.selected_model_type == ("ensemble" if model_type == "auto" else "logistic")
    assert planned.training_dataset_ids == legacy.training_dataset_ids == (1, 3, 100)
    expected_strategy = {
        "random": "stratified_random", "aliases": "stratified_alias_grouped", "official": "grouped_official",
    }[mode]
    assert planned.metric_summary["validation_strategy"] == expected_strategy
    assert planned.metric_summary["selected_cv"]["validation_strategy"] == expected_strategy
    # Auxiliary examples remain last, in source order, on every fit, never prediction.
    for event in trace:
        if event[0] == "fit":
            assert event[1][-2:] == ("aux-0", "aux-1")
        else:
            assert not any(account_id.startswith("aux-") for account_id in event[1])
    assert trace[-1][1] == tuple(account.account_id for account in dataset.accounts) + ("aux-0", "aux-1")
    assert planned.metric_summary["holdout_split"]["enabled"] is (mode != "official")
    if mode != "official":
        assert trace[-2][0] == "predict"
        holdout_ids = set(trace[-2][1])
        assert holdout_ids
        assert all(not holdout_ids.intersection(event[1]) for event in trace[:-1] if event[0] == "fit")
    if mode == "official":
        assert trace[0][1] == tuple(f"user-{index}" for index in range(10, 20)) + ("aux-0", "aux-1")
        assert trace[2][1] == tuple(f"user-{index}" for index in range(10)) + ("aux-0", "aux-1")
        assert plan.fold_ids == (0,) * 10 + (1,) * 10


def test_selection_plan_defensively_normalizes_mutable_options() -> None:
    dataset = _make_dataset_bundle(
        dataset_id=30, source_path="primary.json",
        account_ids=("a", "b", "c", "d"), labels=(0, 1, 0, 1),
    )
    folds = np.asarray([20, 20, 10, 10])
    dataset_ids = [3, 1]
    accounts = list(dataset.accounts)
    plan = ValidationSelectionPlan.from_options(
        accounts, primary_holdout_fraction=0.0, validation_fold_ids=folds,
        validation_fold_dataset_ids=dataset_ids, primary_training_dataset_ids=dataset_ids,
    )
    folds[:] = 9
    dataset_ids.clear()
    accounts.clear()
    assert plan.fold_ids == (1, 1, 0, 0)
    assert plan.fold_dataset_ids == plan.primary_dataset_ids == (3, 1)
    assert plan.accounts == dataset.accounts
    assert plan.n_splits == 2
    with pytest.raises(FrozenInstanceError):
        plan.n_splits = 8


@pytest.mark.parametrize("official_folds", [True, False])
def test_competition_plan_reuses_discovered_fold_membership_and_provenance(official_folds) -> None:
    dataset = _make_dataset_bundle(
        dataset_id=9101, source_path="combined", account_ids=("a", "b", "c", "d"), labels=(0, 1, 0, 1),
    )
    sources = tuple(
        LabeledDatasetSource(
            dataset=replace(dataset, dataset_id=dataset_id, accounts=dataset.accounts[start:start + 2]),
            dataset_json=f"{dataset_id}.json", labels_path=f"{dataset_id}.txt",
        ) for dataset_id, start in ((1, 0), (3, 2))
    )
    discovered = CompetitionLanguageData(
        lang="en", official_sources=sources, official_dataset=dataset,
        grouped_validation_fold_ids=(0, 0, 1, 1) if official_folds else None,
        grouped_validation_dataset_ids=(1, 3) if official_folds else (),
        practice_source=sources[0],
    )
    plan = ValidationSelectionPlan.from_competition(discovered, fallback_folds=4)
    assert plan.accounts == discovered.official_dataset.accounts
    assert plan.fold_ids == discovered.grouped_validation_fold_ids
    assert plan.fold_dataset_ids == discovered.grouped_validation_dataset_ids
    assert plan.primary_dataset_ids == (1, 3)
    assert plan.holdout_fraction == (0.0 if official_folds else 0.2)
    assert plan.n_splits == (2 if official_folds else 4)


@pytest.mark.parametrize("options, message", [
    ({"validation_fold_ids": (0, 0, 1, 1)}, "cannot be combined"),
    ({"validation_fold_ids": (0, 1), "primary_holdout_fraction": 0}, "exactly one fold"),
    ({"validation_fold_ids": (0, 0, 0, 0), "primary_holdout_fraction": 0}, "at least two"),
])
def test_invalid_selection_options_reject_before_estimator_creation(monkeypatch, options, message) -> None:
    dataset = _make_dataset_bundle(
        dataset_id=30, source_path="primary.json",
        account_ids=("a", "b", "c", "d"), labels=(0, 1, 0, 1),
    )
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Invalid selection options reached an estimator")
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", unexpected_fit)
    with pytest.raises(ValueError, match=message):
        train_model_bundle(dataset, model_type="logistic", **options)
    if options.get("primary_holdout_fraction") == 0:
        with pytest.raises(ValueError, match=message):
            cross_validate_accounts(
                list(dataset.accounts), np.asarray([0, 1, 0, 1]), model_type="logistic",
                validation_fold_ids=options["validation_fold_ids"],
            )


def test_selection_plan_rejects_wrong_account_order_and_mixed_options(monkeypatch) -> None:
    dataset = _make_dataset_bundle(
        dataset_id=30, source_path="primary.json",
        account_ids=("a", "b", "c", "d"), labels=(0, 1, 0, 1),
    )
    plan = ValidationSelectionPlan.from_options(dataset.accounts, n_splits=2)
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: pytest.fail("fit"))
    with pytest.raises(ValueError, match="accounts and order"):
        train_model_bundle(replace(dataset, accounts=dataset.accounts[::-1]), selection_plan=plan)
    with pytest.raises(ValueError, match="legacy selection options"):
        train_model_bundle(dataset, selection_plan=plan, primary_holdout_fraction=0)


@pytest.mark.parametrize("folds", [0, 1, 2.5])
def test_selection_plan_validates_random_fold_count_before_fit(monkeypatch, folds) -> None:
    dataset = _make_dataset_bundle(
        dataset_id=30, source_path="primary.json",
        account_ids=("a", "b", "c", "d"), labels=(0, 1, 0, 1),
    )
    monkeypatch.setattr("bot_or_not.modeling.build_estimator", lambda *args, **kwargs: pytest.fail("fit"))
    with pytest.raises(ValueError):
        ValidationSelectionPlan.from_options(dataset.accounts, n_splits=folds)
    with pytest.raises(ValueError):
        train_model_bundle(dataset, n_splits=folds)
    with pytest.raises(ValueError):
        cross_validate_accounts(list(dataset.accounts), np.asarray([0, 1, 0, 1]), "logistic", n_splits=folds)


def _make_dataset_bundle(
    *,
    dataset_id: int,
    source_path: str,
    account_ids: tuple[str, ...],
    labels: tuple[int, ...],
) -> DatasetBundle:
    accounts = []
    for index, (account_id, label) in enumerate(zip(account_ids, labels, strict=True)):
        post = PostRecord(
            post_id=f"{account_id}-post-1",
            author_id=account_id,
            text=f"post-{account_id}",
            created_at=f"2024-03-16T0{index}:00:00.000Z",
            lang="en",
        )
        profile = UserProfile(
            account_id=account_id,
            username=account_id,
            name=account_id.title(),
            description="",
            location="",
            tweet_count=1,
            z_score=float(index),
        )
        accounts.append(
            AccountExample(
                account_id=account_id,
                lang="en",
                profile=profile,
                posts=(post,),
                label=label,
            )
        )
    return DatasetBundle(
        dataset_id=dataset_id,
        lang="en",
        metadata={"source": source_path},
        accounts=tuple(accounts),
        source_path=source_path,
    )
