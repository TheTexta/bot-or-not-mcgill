from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_dataset
from .io_utils import (
    default_submission_path,
    load_model_bundle,
    make_run_directory,
    print_json,
    save_model_bundle,
    write_detection_file,
    write_json_file,
)
from .modeling import evaluate_model_bundle, predict_bot_ids, train_model_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run higher-level competition workflows.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    practice = subparsers.add_parser(
        "practice",
        help="Train in auto mode on labeled English practice data and write a run directory.",
    )
    practice.add_argument("--dataset-json", required=True, help="Path to dataset.posts&users.*.json")
    practice.add_argument("--labels", required=True, help="Path to dataset.bots.*.txt")
    practice.add_argument("--lang", required=True, help="Expected dataset language.")
    practice.add_argument(
        "--run-dir",
        required=True,
        help="Base directory under which a timestamped run folder will be created.",
    )
    practice.add_argument(
        "--team-name",
        help="Optional team name. If provided, also emit a practice-format detections file.",
    )
    practice.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of stratified folds to use during auto selection.",
    )

    final = subparsers.add_parser(
        "final",
        help="Load a trained English model bundle, score an unlabeled dataset, and write a final run directory.",
    )
    final.add_argument("--dataset-json", required=True, help="Path to dataset.posts&users.*.json")
    final.add_argument("--model", required=True, help="Path to an existing ModelBundle artifact.")
    final.add_argument("--team-name", required=True, help="Team name used in the final detections file.")
    final.add_argument(
        "--run-dir",
        required=True,
        help="Base directory under which a timestamped run folder will be created.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "practice":
        _run_practice(args)
        return
    _run_final(args)


def _run_practice(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset_json, labels_path=args.labels, expected_lang=args.lang)
    slug = args.team_name or f"practice-dataset-{dataset.dataset_id}"
    run_dir = make_run_directory(args.run_dir, dataset.lang, slug)

    bundle = train_model_bundle(dataset, model_type="auto", n_splits=args.folds)
    model_path = run_dir / "best-model.joblib"
    save_model_bundle(bundle, model_path)

    artifacts = {
        "best_model": str(model_path),
    }
    selection_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "labels_path": str(Path(args.labels)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "candidate_summaries": bundle.candidate_summaries,
        "artifacts": artifacts,
    }
    selection_report_path = run_dir / "selection-report.json"
    write_json_file(selection_report, selection_report_path)
    artifacts["selection_report"] = str(selection_report_path)

    if args.team_name:
        submission_path = run_dir / default_submission_path(args.team_name, bundle.lang)
        write_detection_file(predict_bot_ids(bundle, dataset), submission_path)
        artifacts["submission"] = str(submission_path)

    evaluation_report = evaluate_model_bundle(bundle, dataset)
    evaluation_report["dataset_json"] = dataset.source_path
    evaluation_report["labels_path"] = str(Path(args.labels))
    evaluation_report["artifacts"] = artifacts
    evaluation_report_path = run_dir / "evaluation-report.json"
    write_json_file(evaluation_report, evaluation_report_path)
    artifacts["evaluation_report"] = str(evaluation_report_path)

    print_json(
        {
            "run_dir": str(run_dir),
            "dataset_id": dataset.dataset_id,
            "lang": dataset.lang,
            "selected_model_type": bundle.selected_model_type,
            "threshold": bundle.threshold,
            "candidate_summaries": bundle.candidate_summaries,
            "artifacts": artifacts,
        }
    )


def _run_final(args: argparse.Namespace) -> None:
    bundle = load_model_bundle(args.model)
    dataset = load_dataset(args.dataset_json, expected_lang=bundle.lang)
    run_dir = make_run_directory(args.run_dir, dataset.lang, args.team_name)

    model_path = run_dir / "best-model.joblib"
    save_model_bundle(bundle, model_path)

    artifacts = {
        "best_model": str(model_path),
    }
    selection_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "source_model": str(Path(args.model)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "candidate_summaries": bundle.candidate_summaries,
        "artifacts": artifacts,
    }
    selection_report_path = run_dir / "selection-report.json"
    write_json_file(selection_report, selection_report_path)
    artifacts["selection_report"] = str(selection_report_path)

    submission_path = run_dir / default_submission_path(args.team_name, bundle.lang)
    bot_ids = predict_bot_ids(bundle, dataset)
    write_detection_file(bot_ids, submission_path)
    artifacts["submission"] = str(submission_path)

    prediction_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "source_model": str(Path(args.model)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "predicted_positive_count": len(bot_ids),
        "artifacts": artifacts,
    }
    prediction_report_path = run_dir / "prediction-report.json"
    write_json_file(prediction_report, prediction_report_path)
    artifacts["prediction_report"] = str(prediction_report_path)

    print_json(
        {
            "run_dir": str(run_dir),
            "dataset_id": dataset.dataset_id,
            "lang": dataset.lang,
            "selected_model_type": bundle.selected_model_type,
            "threshold": bundle.threshold,
            "predicted_positive_count": len(bot_ids),
            "artifacts": artifacts,
        }
    )


if __name__ == "__main__":
    main()
