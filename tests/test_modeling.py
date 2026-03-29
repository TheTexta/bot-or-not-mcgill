from __future__ import annotations

from pathlib import Path

from bot_or_not.io_utils import load_model_bundle, save_model_bundle
from bot_or_not.modeling import SELECTION_RULE_VERSION, select_best_candidate
from bot_or_not.schema import ModelBundle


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
