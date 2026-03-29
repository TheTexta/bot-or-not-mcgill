from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    tp: int
    fp: int
    tn: int
    fn: int


@dataclass(frozen=True, slots=True)
class ThresholdSelection:
    threshold: float
    mean_fold_utility: float
    overall_utility: int


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> ConfusionCounts:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return ConfusionCounts(tp=tp, fp=fp, tn=tn, fn=fn)


def competition_utility(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    counts = confusion_counts(y_true, y_pred)
    return competition_utility_from_counts(counts)


def competition_utility_from_counts(counts: ConfusionCounts) -> int:
    return int((2 * counts.tp) - (6 * counts.fp) - (2 * counts.fn))


def select_operating_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold_ids: np.ndarray | None = None,
) -> ThresholdSelection:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    thresholds = np.unique(np.concatenate((np.array([0.0, 1.0]), y_prob)))

    best_threshold = 1.0
    best_mean_utility = float("-inf")
    best_overall_utility = competition_utility(y_true, y_prob > best_threshold)

    for threshold in thresholds:
        y_pred = (y_prob > threshold).astype(int)
        overall_utility = competition_utility(y_true, y_pred)
        if fold_ids is None:
            mean_fold_utility = float(overall_utility)
        else:
            fold_scores = []
            for fold_id in np.unique(fold_ids):
                mask = fold_ids == fold_id
                fold_scores.append(competition_utility(y_true[mask], y_pred[mask]))
            mean_fold_utility = float(np.mean(fold_scores))

        if (
            mean_fold_utility > best_mean_utility
            or (
                np.isclose(mean_fold_utility, best_mean_utility)
                and float(threshold) > best_threshold
            )
        ):
            best_threshold = float(threshold)
            best_mean_utility = mean_fold_utility
            best_overall_utility = overall_utility

    return ThresholdSelection(
        threshold=best_threshold,
        mean_fold_utility=best_mean_utility,
        overall_utility=best_overall_utility,
    )


def summarize_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob > threshold).astype(int)
    counts = confusion_counts(y_true, y_pred)

    summary: dict[str, float | int] = {
        "threshold": float(threshold),
        "utility": competition_utility_from_counts(counts),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tp": counts.tp,
        "fp": counts.fp,
        "tn": counts.tn,
        "fn": counts.fn,
    }

    if len(np.unique(y_true)) > 1:
        summary["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        summary["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        summary["roc_auc"] = float("nan")
        summary["pr_auc"] = float("nan")

    return summary

