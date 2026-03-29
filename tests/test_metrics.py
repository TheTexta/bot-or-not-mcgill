from __future__ import annotations

import numpy as np

from bot_or_not.metrics import (
    competition_utility,
    confusion_counts,
    select_operating_threshold,
)


def test_confusion_counts_and_competition_utility() -> None:
    y_true = np.asarray([1, 0, 1, 0], dtype=int)
    y_pred = np.asarray([1, 1, 0, 0], dtype=int)

    counts = confusion_counts(y_true, y_pred)

    assert counts.tp == 1
    assert counts.fp == 1
    assert counts.tn == 1
    assert counts.fn == 1
    assert competition_utility(y_true, y_pred) == -6


def test_threshold_selection_prefers_higher_threshold_when_utilities_tie() -> None:
    y_true = np.asarray([0, 0, 0], dtype=int)
    y_prob = np.asarray([0.2, 0.5, 0.8], dtype=float)
    fold_ids = np.asarray([0, 1, 2], dtype=int)

    selection = select_operating_threshold(y_true, y_prob, fold_ids=fold_ids)

    assert selection.threshold == 1.0
    assert selection.mean_fold_utility == 0.0

