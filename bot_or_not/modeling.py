from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Mapping

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .data import AuxiliarySource, CompetitionLanguageData, DatasetValidationError, describe_auxiliary_sources, ensure_labeled
from .features import (
    AccountTextEmbeddingExtractor,
    AccountTextExtractor,
    DenseFeatureExtractor,
    ExtendedDenseFeatureExtractor,
)
from .metrics import select_operating_threshold, summarize_probabilities
from .progress import ProgressBar, log_status
from .schema import AccountExample, DatasetBundle, ModelBundle
from .split_audit import POLICY, alias_groups, ensure_separate_boundaries

FEATURE_VERSION = "v3"
RANDOM_STATE = 42
SUPPORTED_LANGUAGES = ("en", "fr")
SUPPORTED_MODEL_TYPES = ("logistic", "hybridtext", "histgb", "extratrees", "ensemble")
TRAIN_MODEL_TYPES = ("auto",) + SUPPORTED_MODEL_TYPES
ENSEMBLE_COMPONENT_TYPES = ("histgb", "extratrees")
MODEL_TYPE_PREFERENCE = {
    "logistic": 0,
    "hybridtext": 1,
    "histgb": 2,
    "extratrees": 3,
    "ensemble": 4,
}
SELECTION_RULE_VERSION = "utility-desc-fp-asc-threshold-desc-model-pref-v3"
ENSEMBLE_WEIGHT_GRID = tuple(np.linspace(0.0, 1.0, 21))
DEFAULT_PRIMARY_HOLDOUT_FRACTION = 0.2
DEFAULT_AUXILIARY_WEIGHT = 1.0


@dataclass(frozen=True, slots=True)
class ValidationSelectionPlan:
    """Validated selection policy and provenance, bound to primary account order.

    Construct through ``from_options`` or ``from_competition``. Fold IDs are
    tuples rather than mutable arrays; estimators never receive this plan.
    """

    accounts: tuple[AccountExample, ...]
    n_splits: int = 5
    holdout_fraction: float = DEFAULT_PRIMARY_HOLDOUT_FRACTION
    fold_ids: tuple[int, ...] | None = None
    fold_dataset_ids: tuple[int, ...] = ()
    primary_dataset_ids: tuple[int, ...] = ()
    strategy: str = field(init=False)

    def __post_init__(self) -> None:
        accounts = tuple(self.accounts)
        normalized, fold_count = _normalize_validation_fold_ids(
            self.fold_ids, account_count=len(accounts),
        )
        if normalized is not None and self.holdout_fraction > 0:
            raise ValueError(
                "validation_fold_ids cannot be combined with a positive primary_holdout_fraction."
            )
        groups = alias_groups(list(accounts))
        if normalized is not None:
            _validate_alias_fold_boundaries(list(accounts), normalized)
        else:
            # Use the splitter's own parameter checks, without splitting or fitting.
            StratifiedKFold(n_splits=self.n_splits)
        object.__setattr__(self, "accounts", accounts)
        object.__setattr__(self, "fold_ids", None if normalized is None else tuple(normalized.tolist()))
        object.__setattr__(self, "fold_dataset_ids", tuple(int(value) for value in self.fold_dataset_ids))
        object.__setattr__(self, "primary_dataset_ids", tuple(int(value) for value in self.primary_dataset_ids))
        object.__setattr__(self, "n_splits", fold_count or self.n_splits)
        object.__setattr__(self, "strategy", (
            "grouped_official" if normalized is not None
            else "stratified_alias_grouped" if len(set(groups)) < len(accounts)
            else "stratified_random"
        ))

    @classmethod
    def from_options(
        cls,
        accounts: list[AccountExample] | tuple[AccountExample, ...],
        *,
        n_splits: int = 5,
        primary_holdout_fraction: float = DEFAULT_PRIMARY_HOLDOUT_FRACTION,
        validation_fold_ids: np.ndarray | tuple[int, ...] | list[int] | None = None,
        validation_fold_dataset_ids: tuple[int, ...] | list[int] = (),
        primary_training_dataset_ids: tuple[int, ...] | list[int] = (),
    ) -> "ValidationSelectionPlan":
        return cls(
            accounts=tuple(accounts), n_splits=n_splits,
            holdout_fraction=primary_holdout_fraction, fold_ids=validation_fold_ids,
            fold_dataset_ids=validation_fold_dataset_ids,
            primary_dataset_ids=primary_training_dataset_ids,
        )

    @classmethod
    def from_competition(
        cls, data: CompetitionLanguageData, *, fallback_folds: int,
    ) -> "ValidationSelectionPlan":
        return cls.from_options(
            data.official_dataset.accounts,
            n_splits=fallback_folds,
            primary_holdout_fraction=(
                0.0 if data.grouped_validation_fold_ids is not None
                else DEFAULT_PRIMARY_HOLDOUT_FRACTION
            ),
            validation_fold_ids=data.grouped_validation_fold_ids,
            validation_fold_dataset_ids=data.grouped_validation_dataset_ids,
            primary_training_dataset_ids=tuple(source.dataset.dataset_id for source in data.official_sources),
        )


class WeightedEnsembleClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        component_weights: Mapping[str, float] | None = None,
        common_features_only: bool = False,
    ):
        self.component_weights = dict(component_weights or {"histgb": 0.7, "extratrees": 0.3})
        self.common_features_only = common_features_only

    def fit(self, X: list[AccountExample], y: np.ndarray) -> "WeightedEnsembleClassifier":
        self.component_weights_ = _normalize_component_weights(self.component_weights)
        self.component_estimators_ = {
            model_type: build_estimator(
                model_type,
                common_features_only=self.common_features_only,
            )
            for model_type in self.component_weights_
        }
        component_bar = ProgressBar("Ensemble component fits", len(self.component_estimators_))
        for model_type, estimator in self.component_estimators_.items():
            started_at = perf_counter()
            log_status(
                f"Fitting ensemble component '{model_type}' on {len(X)} accounts."
            )
            estimator.fit(X, y)
            component_bar.update(
                detail=f"{model_type} in {perf_counter() - started_at:.1f}s"
            )
        component_bar.close("complete")
        self.classes_ = np.asarray([0, 1], dtype=int)
        return self

    def predict_proba(self, X: list[AccountExample]) -> np.ndarray:
        probabilities = np.zeros(len(X), dtype=float)
        for model_type, estimator in self.component_estimators_.items():
            probabilities += self.component_weights_[model_type] * estimator.predict_proba(X)[:, 1]
        return np.column_stack([1.0 - probabilities, probabilities])


def train_model_bundle(
    dataset: DatasetBundle,
    model_type: str = "auto",
    n_splits: int = 5,
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource] = (),
    primary_holdout_fraction: float = DEFAULT_PRIMARY_HOLDOUT_FRACTION,
    auxiliary_weight: float = DEFAULT_AUXILIARY_WEIGHT,
    auxiliary_common_features_only: bool = False,
    validation_fold_ids: np.ndarray | tuple[int, ...] | list[int] | None = None,
    validation_fold_dataset_ids: tuple[int, ...] | list[int] = (),
    primary_training_dataset_ids: tuple[int, ...] | list[int] | None = None,
    *,
    selection_plan: ValidationSelectionPlan | None = None,
) -> ModelBundle:
    ensure_labeled(dataset)
    _validate_requested_model_type(model_type)
    _validate_training_language(dataset.lang)
    _validate_auxiliary_sources(dataset.lang, auxiliary_sources)
    _validate_auxiliary_training_policy(
        auxiliary_sources=auxiliary_sources,
        auxiliary_weight=auxiliary_weight,
        auxiliary_common_features_only=auxiliary_common_features_only,
    )
    if selection_plan is None:
        selection_plan = ValidationSelectionPlan.from_options(
            dataset.accounts,
            n_splits=n_splits,
            primary_holdout_fraction=primary_holdout_fraction,
            validation_fold_ids=validation_fold_ids,
            validation_fold_dataset_ids=validation_fold_dataset_ids,
            primary_training_dataset_ids=primary_training_dataset_ids or (dataset.dataset_id,),
        )
    else:
        if (
            n_splits != 5 or primary_holdout_fraction != DEFAULT_PRIMARY_HOLDOUT_FRACTION
            or validation_fold_ids is not None or validation_fold_dataset_ids
            or primary_training_dataset_ids is not None
        ):
            raise ValueError("selection_plan cannot be combined with legacy selection options.")
        if selection_plan.accounts != tuple(dataset.accounts):
            raise ValueError("selection_plan must match primary training accounts and order.")
    primary_training_dataset_ids = selection_plan.primary_dataset_ids or (dataset.dataset_id,)
    validation_fold_dataset_ids = selection_plan.fold_dataset_ids
    primary_holdout_fraction = selection_plan.holdout_fraction
    n_splits = selection_plan.n_splits

    account_list = list(dataset.accounts)
    if auxiliary_sources:
        ensure_separate_boundaries([
            account_list,
            [account for source in auxiliary_sources for account in source.dataset.accounts],
        ])
    labels = np.asarray([account.label for account in account_list], dtype=int)
    (
        model_selection_accounts,
        model_selection_labels,
        holdout_accounts,
        holdout_labels,
        holdout_split,
    ) = _split_primary_accounts_for_selection(
        accounts=account_list,
        labels=labels,
        n_splits=n_splits,
        holdout_fraction=0.0 if selection_plan.fold_ids is not None else primary_holdout_fraction,
    )
    auxiliary_accounts, auxiliary_labels, auxiliary_sampling = _collect_auxiliary_training_examples(
        auxiliary_sources,
        auxiliary_weight=auxiliary_weight,
    )
    training_dataset_ids = primary_training_dataset_ids + tuple(
        source.dataset.dataset_id for source in auxiliary_sources
    )
    validation_strategy = selection_plan.strategy
    effective_n_splits = selection_plan.n_splits

    candidate_model_types = _resolve_candidate_model_types(model_type)
    probability_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    candidate_summaries = {}
    candidate_bar = ProgressBar("Candidate models", len(candidate_model_types))
    log_status(
        "Starting training "
        f"lang={dataset.lang} primary_accounts={len(account_list)} "
        f"model_selection_accounts={len(model_selection_accounts)} "
        f"holdout_accounts={len(holdout_accounts)} "
        f"auxiliary_accounts={len(auxiliary_accounts)} folds={n_splits} "
        f"candidates={','.join(candidate_model_types)}"
    )
    for candidate in candidate_model_types:
        log_status(f"Evaluating candidate '{candidate}'.")
        started_at = perf_counter()
        candidate_summaries[candidate] = _cross_validate_accounts(
            model_selection_accounts,
            model_selection_labels,
            model_type=candidate,
            selection_plan=selection_plan,
            probability_cache=probability_cache,
            auxiliary_accounts=auxiliary_accounts,
            auxiliary_labels=auxiliary_labels,
            holdout_account_count=len(holdout_accounts),
            common_features_only=auxiliary_common_features_only,
        )
        candidate_summary = candidate_summaries[candidate]
        candidate_bar.update(
            detail=(
                f"{candidate} utility={candidate_summary['overall']['utility']} "
                f"threshold={candidate_summary['threshold']:.3f} "
                f"in {perf_counter() - started_at:.1f}s"
            )
        )
    candidate_bar.close("selection inputs ready")

    selected_model_type = select_best_candidate(candidate_summaries)
    selected_cv = candidate_summaries[selected_model_type]
    log_status(
        f"Selected model '{selected_model_type}' "
        f"(utility={selected_cv['overall']['utility']}, threshold={selected_cv['threshold']:.3f})."
    )
    selected_holdout = _evaluate_selected_candidate_on_holdout(
        model_selection_accounts=model_selection_accounts,
        model_selection_labels=model_selection_labels,
        holdout_accounts=holdout_accounts,
        holdout_labels=holdout_labels,
        model_type=selected_model_type,
        threshold=float(selected_cv["threshold"]),
        component_weights=selected_cv.get("component_weights"),
        auxiliary_accounts=auxiliary_accounts,
        auxiliary_labels=auxiliary_labels,
        common_features_only=auxiliary_common_features_only,
    )
    estimator = build_estimator(
        selected_model_type,
        component_weights=selected_cv.get("component_weights"),
        common_features_only=auxiliary_common_features_only,
    )
    full_training_accounts = account_list + auxiliary_accounts
    full_training_labels = (
        np.concatenate([labels, auxiliary_labels]).astype(int, copy=False)
        if auxiliary_accounts
        else labels
    )
    final_fit_started_at = perf_counter()
    log_status(
        f"Fitting final '{selected_model_type}' model on {len(full_training_accounts)} accounts."
    )
    estimator.fit(full_training_accounts, full_training_labels)
    log_status(f"Final model fit completed in {perf_counter() - final_fit_started_at:.1f}s.")

    metric_summary = {
        "split_policy": POLICY,
        "selected_model_type": selected_model_type,
        "selected_cv": selected_cv,
        "selected_overall": selected_cv["overall"],
        "primary_dataset_id": dataset.dataset_id,
        "primary_training_dataset_ids": list(primary_training_dataset_ids),
        "primary_dataset_path": dataset.source_path,
        "auxiliary_sources": describe_auxiliary_sources(auxiliary_sources),
        "training_account_count": len(full_training_accounts),
        "primary_account_count": len(account_list),
        "model_selection_account_count": len(model_selection_accounts),
        "holdout_account_count": len(holdout_accounts),
        "auxiliary_account_count": len(auxiliary_accounts),
        "primary_holdout_fraction": float(primary_holdout_fraction),
        "holdout_split": holdout_split,
        "selected_holdout": selected_holdout,
        "validation_strategy": validation_strategy,
        "validation_fold_count": int(effective_n_splits),
        "validation_fold_dataset_ids": list(validation_fold_dataset_ids),
        "auxiliary_policy": {
            "weight": float(auxiliary_weight),
            "common_features_only": bool(auxiliary_common_features_only),
        },
        "auxiliary_sampling": auxiliary_sampling,
    }
    return ModelBundle(
        lang=dataset.lang,
        selected_model_type=selected_model_type,
        feature_version=FEATURE_VERSION,
        estimator=estimator,
        threshold=float(selected_cv["threshold"]),
        training_dataset_ids=training_dataset_ids,
        metric_summary=metric_summary,
        candidate_summaries=candidate_summaries,
        selection_rule_version=SELECTION_RULE_VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def cross_validate_accounts(
    accounts: list[AccountExample],
    labels: np.ndarray,
    model_type: str,
    n_splits: int = 5,
    probability_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    auxiliary_accounts: list[AccountExample] | None = None,
    auxiliary_labels: np.ndarray | None = None,
    holdout_account_count: int = 0,
    common_features_only: bool = False,
    validation_fold_ids: np.ndarray | None = None,
    validation_strategy: str = "stratified_random",
    validation_fold_dataset_ids: tuple[int, ...] | list[int] = (),
) -> dict[str, object]:
    _validate_model_type(model_type)
    plan = ValidationSelectionPlan.from_options(
        accounts, n_splits=n_splits, primary_holdout_fraction=0.0,
        validation_fold_ids=validation_fold_ids,
        validation_fold_dataset_ids=validation_fold_dataset_ids,
    )
    # Alias grouping takes precedence over the caller-supplied summary label.
    if plan.strategy == "stratified_alias_grouped":
        validation_strategy = plan.strategy
    return _cross_validate_accounts(
        accounts, labels, model_type=model_type, selection_plan=plan,
        probability_cache=probability_cache, auxiliary_accounts=auxiliary_accounts,
        auxiliary_labels=auxiliary_labels, holdout_account_count=holdout_account_count,
        common_features_only=common_features_only, validation_strategy=validation_strategy,
    )


def _cross_validate_accounts(
    accounts: list[AccountExample],
    labels: np.ndarray,
    model_type: str,
    *,
    selection_plan: ValidationSelectionPlan,
    probability_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    auxiliary_accounts: list[AccountExample] | None = None,
    auxiliary_labels: np.ndarray | None = None,
    holdout_account_count: int = 0,
    common_features_only: bool = False,
    validation_strategy: str | None = None,
) -> dict[str, object]:
    validation_fold_ids = (
        None if selection_plan.fold_ids is None
        else np.asarray(selection_plan.fold_ids, dtype=int)
    )
    validation_strategy = validation_strategy if validation_strategy is not None else selection_plan.strategy
    auxiliary_accounts = auxiliary_accounts or []
    auxiliary_labels = (
        np.asarray(auxiliary_labels, dtype=int)
        if auxiliary_labels is not None
        else np.asarray([], dtype=int)
    )
    validation_fold_dataset_ids = selection_plan.fold_dataset_ids
    effective_n_splits = selection_plan.n_splits
    if model_type == "ensemble":
        log_status("Collecting cached component probabilities for ensemble blending.")
        histgb_probabilities, fold_ids = _get_or_compute_oof_probabilities(
            accounts=accounts,
            labels=labels,
            model_type="histgb",
            n_splits=effective_n_splits,
            probability_cache=probability_cache,
            auxiliary_accounts=auxiliary_accounts,
            auxiliary_labels=auxiliary_labels,
            common_features_only=common_features_only,
            validation_fold_ids=validation_fold_ids,
        )
        extratrees_probabilities, _ = _get_or_compute_oof_probabilities(
            accounts=accounts,
            labels=labels,
            model_type="extratrees",
            n_splits=effective_n_splits,
            probability_cache=probability_cache,
            auxiliary_accounts=auxiliary_accounts,
            auxiliary_labels=auxiliary_labels,
            common_features_only=common_features_only,
            validation_fold_ids=validation_fold_ids,
        )
        component_weights, blended_probabilities = _select_ensemble_component_weights(
            labels=labels,
            fold_ids=fold_ids,
            histgb_probabilities=histgb_probabilities,
            extratrees_probabilities=extratrees_probabilities,
        )
        summary = _summarize_cross_validation(
            labels=labels,
            probabilities=blended_probabilities,
            fold_ids=fold_ids,
            n_splits=effective_n_splits,
            model_type=model_type,
            extra_summary={
                "component_models": list(ENSEMBLE_COMPONENT_TYPES),
                "component_weights": component_weights,
                "model_selection_account_count": len(accounts),
                "holdout_account_count": holdout_account_count,
                "auxiliary_account_count": len(auxiliary_accounts),
                "validation_strategy": validation_strategy,
                "validation_fold_dataset_ids": list(validation_fold_dataset_ids),
            },
        )
        log_status(
            "Candidate 'ensemble' complete "
            f"utility={summary['overall']['utility']} fp={summary['overall']['fp']} "
            f"threshold={summary['threshold']:.3f}"
        )
        return summary

    oof_probabilities, fold_ids = _get_or_compute_oof_probabilities(
        accounts=accounts,
        labels=labels,
        model_type=model_type,
        n_splits=effective_n_splits,
        probability_cache=probability_cache,
        auxiliary_accounts=auxiliary_accounts,
        auxiliary_labels=auxiliary_labels,
        common_features_only=common_features_only,
        validation_fold_ids=validation_fold_ids,
    )
    summary = _summarize_cross_validation(
        labels=labels,
        probabilities=oof_probabilities,
        fold_ids=fold_ids,
        n_splits=effective_n_splits,
        model_type=model_type,
        extra_summary={
            "model_selection_account_count": len(accounts),
            "holdout_account_count": holdout_account_count,
            "auxiliary_account_count": len(auxiliary_accounts),
            "validation_strategy": validation_strategy,
            "validation_fold_dataset_ids": list(validation_fold_dataset_ids),
        },
    )
    log_status(
        f"Candidate '{model_type}' complete "
        f"utility={summary['overall']['utility']} fp={summary['overall']['fp']} "
        f"threshold={summary['threshold']:.3f}"
    )
    return summary


def predict_account_probabilities(bundle: ModelBundle, dataset: DatasetBundle) -> np.ndarray:
    _validate_bundle_language(bundle, dataset)
    log_status(
        f"Scoring {len(dataset.accounts)} accounts with model '{bundle.selected_model_type}' for lang={dataset.lang}."
    )
    probabilities = bundle.estimator.predict_proba(list(dataset.accounts))[:, 1]
    return np.asarray(probabilities, dtype=float)


def predict_bot_ids(bundle: ModelBundle, dataset: DatasetBundle) -> list[str]:
    probabilities = predict_account_probabilities(bundle, dataset)
    return [
        account.account_id
        for account, probability in zip(dataset.accounts, probabilities)
        if probability > bundle.threshold
    ]


def evaluate_model_bundle(bundle: ModelBundle, dataset: DatasetBundle) -> dict[str, object]:
    ensure_labeled(dataset)
    log_status(
        f"Evaluating model '{bundle.selected_model_type}' on dataset {dataset.dataset_id} ({len(dataset.accounts)} accounts)."
    )
    probabilities = predict_account_probabilities(bundle, dataset)
    labels = np.asarray([account.label for account in dataset.accounts], dtype=int)
    evaluation = summarize_probabilities(labels, probabilities, threshold=bundle.threshold)
    evaluation["dataset_id"] = dataset.dataset_id
    evaluation["dataset_lang"] = dataset.lang
    evaluation["selected_model_type"] = bundle.selected_model_type
    evaluation["feature_version"] = bundle.feature_version
    evaluation["selection_rule_version"] = bundle.selection_rule_version
    evaluation["threshold"] = bundle.threshold
    evaluation["independence_status"] = (
        "Not established by this score; requires a frozen "
        "train/development/evaluation split audit and source review."
    )
    evaluation["predicted_positive_count"] = int(np.sum(probabilities > bundle.threshold))
    evaluation["training_dataset_ids"] = list(bundle.training_dataset_ids)
    evaluation["auxiliary_sources"] = list(bundle.metric_summary.get("auxiliary_sources", []))
    primary_dataset_id = bundle.metric_summary.get("primary_dataset_id")
    selected_holdout = bundle.metric_summary.get("selected_holdout")
    if dataset.dataset_id == primary_dataset_id:
        evaluation["evaluation_scope"] = "primary_dataset_refit"
        if selected_holdout is not None:
            evaluation["selected_holdout"] = selected_holdout
    else:
        evaluation["evaluation_scope"] = "labeled_dataset"
    log_status(
        "Evaluation complete "
        f"utility={evaluation['utility']} fp={evaluation['fp']} threshold={bundle.threshold:.3f}"
    )
    return evaluation


def select_best_candidate(candidate_summaries: dict[str, dict[str, object]]) -> str:
    if not candidate_summaries:
        raise ValueError("candidate_summaries must contain at least one model summary.")

    return max(
        candidate_summaries,
        key=lambda model_type: _candidate_selection_key(model_type, candidate_summaries[model_type]),
    )


def build_estimator(
    model_type: str,
    component_weights: Mapping[str, float] | None = None,
    common_features_only: bool = False,
) -> BaseEstimator:
    _validate_model_type(model_type)
    if model_type == "logistic":
        base_estimator = Pipeline(
            steps=[
                (
                    "features",
                    FeatureUnion(
                        transformer_list=[
                            (
                                "text",
                                Pipeline(
                                    steps=[
                                        ("extract", AccountTextExtractor()),
                                        (
                                            "tfidf",
                                            TfidfVectorizer(
                                                analyzer="char",
                                                ngram_range=(3, 5),
                                                lowercase=True,
                                                min_df=2,
                                                max_features=100_000,
                                                sublinear_tf=True,
                                                strip_accents="unicode",
                                            ),
                                        ),
                                    ]
                                ),
                            ),
                            (
                                "dense",
                                Pipeline(
                                    steps=[
                                        ("extract", DenseFeatureExtractor(common_features_only=common_features_only)),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=5_000,
                        random_state=RANDOM_STATE,
                        solver="liblinear",
                    ),
                ),
            ]
        )
        return CalibratedClassifierCV(
            estimator=base_estimator,
            cv=3,
            method="sigmoid",
        )

    if model_type == "histgb":
        base_estimator = Pipeline(
            steps=[
                ("features", DenseFeatureExtractor(common_features_only=common_features_only)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_depth=3,
                        max_iter=300,
                        min_samples_leaf=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        return CalibratedClassifierCV(
            estimator=base_estimator,
            cv=3,
            method="sigmoid",
        )

    if model_type == "hybridtext":
        base_estimator = Pipeline(
            steps=[
                (
                    "features",
                    FeatureUnion(
                        transformer_list=[
                            (
                                "word_embedding",
                                AccountTextEmbeddingExtractor(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    max_features=40_000,
                                    n_components=64,
                                    min_df=1,
                                    name_prefix="word_embedding",
                                ),
                            ),
                            (
                                "char_embedding",
                                AccountTextEmbeddingExtractor(
                                    analyzer="char",
                                    ngram_range=(3, 5),
                                    max_features=60_000,
                                    n_components=48,
                                    min_df=1,
                                    name_prefix="char_embedding",
                                ),
                            ),
                            (
                                "dense",
                                Pipeline(
                                    steps=[
                                        (
                                            "extract",
                                            ExtendedDenseFeatureExtractor(
                                                common_features_only=common_features_only
                                            ),
                                        ),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.5,
                        max_iter=5_000,
                        random_state=RANDOM_STATE,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        return CalibratedClassifierCV(
            estimator=base_estimator,
            cv=3,
            method="sigmoid",
        )

    if model_type == "extratrees":
        base_estimator = Pipeline(
            steps=[
                ("features", ExtendedDenseFeatureExtractor(common_features_only=common_features_only)),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        return CalibratedClassifierCV(
            estimator=base_estimator,
            cv=3,
            method="sigmoid",
        )

    return WeightedEnsembleClassifier(
        component_weights=component_weights,
        common_features_only=common_features_only,
    )


def _validate_model_type(model_type: str) -> None:
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"Unsupported model_type {model_type!r}. Expected one of {SUPPORTED_MODEL_TYPES}.")


def _validate_requested_model_type(model_type: str) -> None:
    if model_type not in TRAIN_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Expected one of {TRAIN_MODEL_TYPES}."
        )


def _resolve_candidate_model_types(model_type: str) -> tuple[str, ...]:
    if model_type == "auto":
        return SUPPORTED_MODEL_TYPES
    return (model_type,)


def _candidate_selection_key(
    model_type: str,
    candidate_summary: dict[str, object],
) -> tuple[float, float, float, int]:
    overall = candidate_summary["overall"]
    utility = float(overall["utility"])
    false_positives = float(overall["fp"])
    threshold = float(candidate_summary["threshold"])
    model_preference = MODEL_TYPE_PREFERENCE[model_type]
    return (utility, -false_positives, threshold, model_preference)


def _validate_bundle_language(bundle: ModelBundle, dataset: DatasetBundle) -> None:
    if dataset.lang != bundle.lang:
        raise DatasetValidationError(
            f"Model language {bundle.lang!r} does not match dataset language {dataset.lang!r}."
        )


def _validate_training_language(lang: str) -> None:
    if lang not in SUPPORTED_LANGUAGES:
        raise DatasetValidationError(
            f"Unsupported training language {lang!r}. Expected one of {SUPPORTED_LANGUAGES}."
        )


def _validate_auxiliary_training_policy(
    *,
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource],
    auxiliary_weight: float,
    auxiliary_common_features_only: bool,
) -> None:
    if not auxiliary_sources:
        if not np.isclose(auxiliary_weight, DEFAULT_AUXILIARY_WEIGHT):
            raise ValueError("auxiliary_weight requires at least one auxiliary source.")
        if auxiliary_common_features_only:
            raise ValueError("auxiliary_common_features_only requires at least one auxiliary source.")
        return

    if auxiliary_weight <= 0.0 or auxiliary_weight > 1.0:
        raise ValueError("auxiliary_weight must be greater than 0.0 and at most 1.0.")


def _split_primary_accounts_for_selection(
    *,
    accounts: list[AccountExample],
    labels: np.ndarray,
    n_splits: int,
    holdout_fraction: float,
) -> tuple[list[AccountExample], np.ndarray, list[AccountExample], np.ndarray, dict[str, object]]:
    labels = np.asarray(labels, dtype=int)
    split_summary: dict[str, object] = {
        "enabled": False,
        "fraction": float(holdout_fraction),
        "account_count": 0,
        "positive_count": 0,
        "negative_count": 0,
    }
    if holdout_fraction <= 0:
        split_summary["reason"] = "disabled"
        return accounts, labels, [], np.asarray([], dtype=int), split_summary

    indices = np.arange(len(accounts))
    groups = np.asarray(alias_groups(accounts), dtype=int)
    unique_groups = np.unique(groups)
    grouped = len(unique_groups) < len(accounts)
    try:
        split_units = unique_groups if grouped else indices
        unit_labels = (
            np.asarray([labels[np.flatnonzero(groups == group)[0]] for group in unique_groups])
            if grouped else labels
        )
        selection_indices, holdout_indices = train_test_split(
            split_units,
            test_size=holdout_fraction,
            random_state=RANDOM_STATE,
            shuffle=True,
            stratify=unit_labels,
        )
        if grouped:
            selection_indices = indices[np.isin(groups, selection_indices)]
            holdout_indices = indices[np.isin(groups, holdout_indices)]
    except ValueError as exc:
        if grouped:
            raise ValueError(
                "Cannot reserve requested alias-grouped holdout; provide more "
                "independent groups or explicitly disable holdout."
            ) from exc
        split_summary["reason"] = f"holdout disabled: {exc}"
        log_status(str(split_summary["reason"]))
        return accounts, labels, [], np.asarray([], dtype=int), split_summary

    selection_indices = np.sort(selection_indices)
    holdout_indices = np.sort(holdout_indices)
    selection_labels = labels[selection_indices]
    holdout_labels = labels[holdout_indices]
    selection_class_counts = np.bincount(selection_labels, minlength=2)
    if len(np.unique(holdout_labels)) < 2:
        if grouped:
            raise ValueError("Alias-grouped holdout does not contain both classes.")
        split_summary["reason"] = "holdout disabled: holdout split does not contain both classes."
        log_status(str(split_summary["reason"]))
        return accounts, labels, [], np.asarray([], dtype=int), split_summary
    if int(np.min(selection_class_counts)) < n_splits:
        if grouped:
            raise ValueError("Alias-grouped holdout leaves too few selection examples for requested folds.")
        split_summary["reason"] = (
            f"holdout disabled: model-selection split leaves fewer than {n_splits} "
            "examples in at least one class."
        )
        log_status(str(split_summary["reason"]))
        return accounts, labels, [], np.asarray([], dtype=int), split_summary

    holdout_accounts = [accounts[index] for index in holdout_indices]
    split_summary.update(
        {
            "enabled": True,
            "grouping": "exact_account_or_timeline" if grouped else "unique_accounts",
            "account_count": len(holdout_indices),
            "positive_count": int(np.sum(holdout_labels)),
            "negative_count": int(len(holdout_labels) - np.sum(holdout_labels)),
        }
    )
    log_status(
        "Reserved primary holdout "
        f"accounts={split_summary['account_count']} "
        f"positive={split_summary['positive_count']} "
        f"negative={split_summary['negative_count']}."
    )
    return (
        [accounts[index] for index in selection_indices],
        selection_labels,
        holdout_accounts,
        holdout_labels,
        split_summary,
    )


def _evaluate_selected_candidate_on_holdout(
    *,
    model_selection_accounts: list[AccountExample],
    model_selection_labels: np.ndarray,
    holdout_accounts: list[AccountExample],
    holdout_labels: np.ndarray,
    model_type: str,
    threshold: float,
    component_weights: Mapping[str, float] | None,
    auxiliary_accounts: list[AccountExample],
    auxiliary_labels: np.ndarray,
    common_features_only: bool,
) -> dict[str, object] | None:
    if not holdout_accounts:
        return None

    estimator = build_estimator(
        model_type,
        component_weights=component_weights,
        common_features_only=common_features_only,
    )
    fit_accounts = model_selection_accounts + auxiliary_accounts
    fit_labels = (
        np.concatenate([model_selection_labels, auxiliary_labels]).astype(int, copy=False)
        if auxiliary_accounts
        else model_selection_labels
    )
    log_status(
        f"Evaluating selected model '{model_type}' on primary holdout ({len(holdout_accounts)} accounts)."
    )
    estimator.fit(fit_accounts, fit_labels)
    probabilities = estimator.predict_proba(holdout_accounts)[:, 1]
    holdout_summary = summarize_probabilities(holdout_labels, probabilities, threshold=threshold)
    holdout_summary["evaluation_scope"] = "primary_heldout_evaluation"
    holdout_summary["fit_account_count"] = len(fit_accounts)
    holdout_summary["holdout_account_count"] = len(holdout_accounts)
    holdout_summary["holdout_positive_count"] = int(np.sum(holdout_labels))
    holdout_summary["holdout_negative_count"] = int(len(holdout_labels) - np.sum(holdout_labels))
    log_status(
        "Primary holdout evaluation complete "
        f"utility={holdout_summary['utility']} fp={holdout_summary['fp']} threshold={threshold:.3f}"
    )
    return holdout_summary


def _get_or_compute_oof_probabilities(
    *,
    accounts: list[AccountExample],
    labels: np.ndarray,
    model_type: str,
    n_splits: int,
    probability_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    auxiliary_accounts: list[AccountExample] | None,
    auxiliary_labels: np.ndarray | None,
    common_features_only: bool,
    validation_fold_ids: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if probability_cache is not None and model_type in probability_cache:
        log_status(f"Reusing cached out-of-fold probabilities for '{model_type}'.")
        return probability_cache[model_type]

    oof_probabilities = np.zeros(len(accounts), dtype=float)
    fold_ids = np.full(len(accounts), -1, dtype=int)
    fold_bar = ProgressBar(f"{model_type} CV folds", n_splits)

    if validation_fold_ids is None:
        groups = np.asarray(alias_groups(accounts))
        if len(np.unique(groups)) < len(accounts):
            group_labels = [labels[np.flatnonzero(groups == group)[0]] for group in np.unique(groups)]
            if min(Counter(group_labels).get(label, 0) for label in (0, 1)) < n_splits:
                raise ValueError("Too few independent alias groups per class for requested validation folds.")
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            split_iterator = splitter.split(np.zeros(len(accounts)), labels, groups)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            split_iterator = splitter.split(np.zeros(len(accounts)), labels)
    else:
        _validate_alias_fold_boundaries(accounts, validation_fold_ids)
        split_iterator = _iter_predefined_validation_splits(validation_fold_ids)

    if auxiliary_accounts:
        ensure_separate_boundaries([accounts, auxiliary_accounts])

    for fold_index, (train_index, valid_index) in enumerate(split_iterator):
        estimator = build_estimator(model_type, common_features_only=common_features_only)
        train_accounts = [accounts[index] for index in train_index]
        train_labels = labels[train_index]
        if len(np.unique(train_labels)) < 2:
            raise ValueError(
                f"Validation fold {fold_index} leaves only one class in training for model_type={model_type!r}."
            )
        if auxiliary_accounts:
            train_accounts = train_accounts + auxiliary_accounts
            train_labels = np.concatenate([train_labels, auxiliary_labels]).astype(int, copy=False)
        valid_accounts = [accounts[index] for index in valid_index]
        fold_started_at = perf_counter()
        estimator.fit(train_accounts, train_labels)
        probabilities = estimator.predict_proba(valid_accounts)[:, 1]
        oof_probabilities[valid_index] = probabilities
        fold_ids[valid_index] = fold_index
        fold_bar.update(
            detail=(
                f"fold {fold_index + 1}/{n_splits} "
                f"train={len(train_accounts)} valid={len(valid_accounts)} "
                f"in {perf_counter() - fold_started_at:.1f}s"
            )
        )

    fold_bar.close("complete")

    if probability_cache is not None:
        probability_cache[model_type] = (oof_probabilities, fold_ids)
    return oof_probabilities, fold_ids


def _validate_alias_fold_boundaries(accounts: list[AccountExample], fold_ids: np.ndarray) -> None:
    ensure_separate_boundaries([
        [account for account, fold in zip(accounts, fold_ids) if fold == fold_id]
        for fold_id in np.unique(fold_ids)
    ])


def _summarize_cross_validation(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    fold_ids: np.ndarray,
    n_splits: int,
    model_type: str,
    extra_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    threshold_choice = select_operating_threshold(labels, probabilities, fold_ids=fold_ids)
    fold_summaries = []
    for fold_index in range(n_splits):
        mask = fold_ids == fold_index
        fold_summary = summarize_probabilities(
            labels[mask],
            probabilities[mask],
            threshold=threshold_choice.threshold,
        )
        fold_summary["fold"] = fold_index
        fold_summaries.append(fold_summary)

    overall_summary = summarize_probabilities(
        labels,
        probabilities,
        threshold=threshold_choice.threshold,
    )
    overall_summary["mean_fold_utility"] = float(threshold_choice.mean_fold_utility)
    overall_summary["overall_threshold_search_utility"] = int(threshold_choice.overall_utility)

    summary = {
        "evaluation_scope": "oof_selection",
        "model_type": model_type,
        "feature_version": FEATURE_VERSION,
        "folds": n_splits,
        "threshold": float(threshold_choice.threshold),
        "overall": overall_summary,
        "per_fold": fold_summaries,
    }
    if extra_summary:
        summary.update(extra_summary)
    return summary


def _select_ensemble_component_weights(
    *,
    labels: np.ndarray,
    fold_ids: np.ndarray,
    histgb_probabilities: np.ndarray,
    extratrees_probabilities: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    best_weights = {"histgb": 1.0, "extratrees": 0.0}
    best_probabilities = histgb_probabilities
    best_key = None
    weight_bar = ProgressBar("Ensemble weight search", len(ENSEMBLE_WEIGHT_GRID))

    for extratrees_weight in ENSEMBLE_WEIGHT_GRID:
        histgb_weight = 1.0 - extratrees_weight
        blended_probabilities = (
            histgb_weight * histgb_probabilities
            + extratrees_weight * extratrees_probabilities
        )
        threshold_choice = select_operating_threshold(
            labels,
            blended_probabilities,
            fold_ids=fold_ids,
        )
        overall_summary = summarize_probabilities(
            labels,
            blended_probabilities,
            threshold=threshold_choice.threshold,
        )
        selection_key = (
            float(threshold_choice.mean_fold_utility),
            float(overall_summary["utility"]),
            -float(overall_summary["fp"]),
            float(threshold_choice.threshold),
            float(histgb_weight),
        )
        if best_key is None or selection_key > best_key:
            best_key = selection_key
            best_weights = {
                "histgb": float(histgb_weight),
                "extratrees": float(extratrees_weight),
            }
            best_probabilities = blended_probabilities
        weight_bar.update(detail=f"histgb={histgb_weight:.2f} extratrees={extratrees_weight:.2f}")

    weight_bar.close(
        detail=(
            f"best histgb={best_weights['histgb']:.2f} "
            f"extratrees={best_weights['extratrees']:.2f}"
        )
    )
    return best_weights, best_probabilities


def _normalize_component_weights(component_weights: Mapping[str, float]) -> dict[str, float]:
    invalid_models = sorted(set(component_weights) - set(ENSEMBLE_COMPONENT_TYPES))
    if invalid_models:
        raise ValueError(
            f"Unsupported ensemble component(s) {invalid_models!r}. "
            f"Expected only {ENSEMBLE_COMPONENT_TYPES}."
        )

    total_weight = float(sum(component_weights.values()))
    if total_weight <= 0:
        raise ValueError("Ensemble component weights must sum to a positive value.")

    return {
        model_type: float(weight) / total_weight
        for model_type, weight in component_weights.items()
        if float(weight) > 0.0
    }


def _collect_auxiliary_training_examples(
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource],
    auxiliary_weight: float = DEFAULT_AUXILIARY_WEIGHT,
) -> tuple[list[AccountExample], np.ndarray, list[dict[str, object]]]:
    accounts: list[AccountExample] = []
    labels: list[int] = []
    sampling_summary: list[dict[str, object]] = []
    for source in auxiliary_sources:
        ensure_labeled(source.dataset)
        source_accounts = list(source.dataset.accounts)
        source_labels = np.asarray([int(account.label) for account in source_accounts], dtype=int)
        sampled_accounts, sampled_labels = _sample_auxiliary_accounts(
            source_accounts,
            source_labels,
            auxiliary_weight=auxiliary_weight,
        )
        for account in sampled_accounts:
            accounts.append(account)
        labels.extend(sampled_labels.astype(int, copy=False).tolist())
        sampling_summary.append(
            {
                "source_name": source.name,
                "input_account_count": len(source_accounts),
                "effective_account_count": len(sampled_accounts),
                "weight": float(auxiliary_weight),
            }
        )
    return accounts, np.asarray(labels, dtype=int), sampling_summary


def _sample_auxiliary_accounts(
    accounts: list[AccountExample],
    labels: np.ndarray,
    *,
    auxiliary_weight: float,
) -> tuple[list[AccountExample], np.ndarray]:
    labels = np.asarray(labels, dtype=int)
    if auxiliary_weight >= 1.0 or not accounts:
        return accounts, labels

    class_count = len(np.unique(labels))
    sample_count = int(round(len(accounts) * auxiliary_weight))
    sample_count = max(class_count, sample_count)
    sample_count = min(sample_count, len(accounts))
    if sample_count >= len(accounts):
        return accounts, labels

    indices = np.arange(len(accounts))
    try:
        sampled_indices, _ = train_test_split(
            indices,
            train_size=sample_count,
            random_state=RANDOM_STATE,
            shuffle=True,
            stratify=labels,
        )
    except ValueError:
        return accounts, labels

    sampled_indices = np.sort(sampled_indices)
    sampled_accounts = [accounts[index] for index in sampled_indices]
    return sampled_accounts, labels[sampled_indices]


def _validate_auxiliary_sources(
    expected_lang: str,
    auxiliary_sources: tuple[AuxiliarySource, ...] | list[AuxiliarySource],
) -> None:
    for source in auxiliary_sources:
        ensure_labeled(source.dataset)
        if source.dataset.lang != expected_lang:
            raise DatasetValidationError(
                f"Auxiliary source {source.name!r} has language {source.dataset.lang!r}, "
                f"expected {expected_lang!r}."
            )


def _normalize_validation_fold_ids(
    validation_fold_ids: np.ndarray | tuple[int, ...] | list[int] | None,
    *,
    account_count: int,
) -> tuple[np.ndarray | None, int]:
    if validation_fold_ids is None:
        return None, 0

    normalized = np.asarray(validation_fold_ids, dtype=int)
    if normalized.shape != (account_count,):
        raise ValueError(
            "validation_fold_ids must provide exactly one fold id per primary training account."
        )

    unique_fold_ids = np.unique(normalized)
    if len(unique_fold_ids) < 2:
        raise ValueError("validation_fold_ids must contain at least two distinct folds.")

    remapped = np.zeros(account_count, dtype=int)
    for fold_index, fold_id in enumerate(unique_fold_ids):
        remapped[normalized == fold_id] = fold_index
    return remapped, int(len(unique_fold_ids))


def _iter_predefined_validation_splits(
    validation_fold_ids: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.arange(len(validation_fold_ids))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_id in np.unique(validation_fold_ids):
        valid_index = indices[validation_fold_ids == fold_id]
        train_index = indices[validation_fold_ids != fold_id]
        if len(valid_index) == 0 or len(train_index) == 0:
            raise ValueError("validation_fold_ids produced an empty train or validation split.")
        splits.append((train_index, valid_index))
    return splits
