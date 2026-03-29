from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .data import DatasetValidationError, ensure_labeled
from .features import AccountTextExtractor, DenseFeatureExtractor
from .metrics import select_operating_threshold, summarize_probabilities
from .schema import AccountExample, DatasetBundle, ModelBundle

FEATURE_VERSION = "v1"
RANDOM_STATE = 42
SUPPORTED_LANGUAGES = ("en", "fr")
SUPPORTED_MODEL_TYPES = ("logistic", "histgb")
TRAIN_MODEL_TYPES = ("auto",) + SUPPORTED_MODEL_TYPES
SELECTION_RULE_VERSION = "utility-desc-fp-asc-threshold-desc-histgb-v1"


def train_model_bundle(
    dataset: DatasetBundle,
    model_type: str = "auto",
    n_splits: int = 5,
) -> ModelBundle:
    ensure_labeled(dataset)
    _validate_requested_model_type(model_type)
    _validate_training_language(dataset.lang)

    account_list = list(dataset.accounts)
    labels = np.asarray([account.label for account in account_list], dtype=int)

    candidate_model_types = _resolve_candidate_model_types(model_type)
    candidate_summaries = {
        candidate: cross_validate_accounts(
            account_list,
            labels,
            model_type=candidate,
            n_splits=n_splits,
        )
        for candidate in candidate_model_types
    }
    selected_model_type = select_best_candidate(candidate_summaries)
    selected_cv = candidate_summaries[selected_model_type]

    estimator = build_estimator(selected_model_type)
    estimator.fit(account_list, labels)

    metric_summary = {
        "selected_model_type": selected_model_type,
        "selected_cv": selected_cv,
        "selected_overall": selected_cv["overall"],
    }
    return ModelBundle(
        lang=dataset.lang,
        selected_model_type=selected_model_type,
        feature_version=FEATURE_VERSION,
        estimator=estimator,
        threshold=float(selected_cv["threshold"]),
        training_dataset_ids=(dataset.dataset_id,),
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
) -> dict[str, object]:
    _validate_model_type(model_type)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_probabilities = np.zeros(len(accounts), dtype=float)
    fold_ids = np.full(len(accounts), -1, dtype=int)

    for fold_index, (train_index, valid_index) in enumerate(
        splitter.split(np.zeros(len(accounts)), labels)
    ):
        estimator = build_estimator(model_type)
        train_accounts = [accounts[index] for index in train_index]
        valid_accounts = [accounts[index] for index in valid_index]
        estimator.fit(train_accounts, labels[train_index])
        probabilities = estimator.predict_proba(valid_accounts)[:, 1]
        oof_probabilities[valid_index] = probabilities
        fold_ids[valid_index] = fold_index

    threshold_choice = select_operating_threshold(labels, oof_probabilities, fold_ids=fold_ids)
    fold_summaries = []
    for fold_index in range(n_splits):
        mask = fold_ids == fold_index
        fold_summary = summarize_probabilities(
            labels[mask],
            oof_probabilities[mask],
            threshold=threshold_choice.threshold,
        )
        fold_summary["fold"] = fold_index
        fold_summaries.append(fold_summary)

    overall_summary = summarize_probabilities(
        labels,
        oof_probabilities,
        threshold=threshold_choice.threshold,
    )
    overall_summary["mean_fold_utility"] = float(threshold_choice.mean_fold_utility)
    overall_summary["overall_threshold_search_utility"] = int(threshold_choice.overall_utility)

    return {
        "model_type": model_type,
        "feature_version": FEATURE_VERSION,
        "folds": n_splits,
        "threshold": float(threshold_choice.threshold),
        "overall": overall_summary,
        "per_fold": fold_summaries,
    }


def predict_account_probabilities(bundle: ModelBundle, dataset: DatasetBundle) -> np.ndarray:
    _validate_bundle_language(bundle, dataset)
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
    probabilities = predict_account_probabilities(bundle, dataset)
    labels = np.asarray([account.label for account in dataset.accounts], dtype=int)
    evaluation = summarize_probabilities(labels, probabilities, threshold=bundle.threshold)
    evaluation["dataset_id"] = dataset.dataset_id
    evaluation["dataset_lang"] = dataset.lang
    evaluation["selected_model_type"] = bundle.selected_model_type
    evaluation["feature_version"] = bundle.feature_version
    evaluation["selection_rule_version"] = bundle.selection_rule_version
    evaluation["threshold"] = bundle.threshold
    evaluation["predicted_positive_count"] = int(np.sum(probabilities > bundle.threshold))
    return evaluation


def select_best_candidate(candidate_summaries: dict[str, dict[str, object]]) -> str:
    if not candidate_summaries:
        raise ValueError("candidate_summaries must contain at least one model summary.")

    return max(
        candidate_summaries,
        key=lambda model_type: _candidate_selection_key(model_type, candidate_summaries[model_type]),
    )


def build_estimator(model_type: str) -> CalibratedClassifierCV:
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
                                        ("extract", DenseFeatureExtractor()),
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
    else:
        base_estimator = Pipeline(
            steps=[
                ("features", DenseFeatureExtractor()),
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


def _candidate_selection_key(model_type: str, candidate_summary: dict[str, object]) -> tuple[float, float, float, int]:
    overall = candidate_summary["overall"]
    utility = float(overall["utility"])
    false_positives = float(overall["fp"])
    threshold = float(candidate_summary["threshold"])
    histgb_preference = int(model_type == "histgb")
    return (utility, -false_positives, threshold, histgb_preference)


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
