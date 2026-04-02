from __future__ import annotations

import argparse
from pathlib import Path

from .data import ensure_unique_account_ids, load_auxiliary_sources, load_dataset
from .io_utils import (
    default_submission_path,
    ensure_subdir,
    load_model_bundle,
    make_run_directory,
    print_json,
    save_model_bundle,
    write_detection_file,
    write_json_file,
)
from .modeling import evaluate_model_bundle, predict_bot_ids, train_model_bundle
from .progress import ProgressBar, log_status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run higher-level competition workflows.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    practice = subparsers.add_parser(
        "practice",
        help="Train in auto mode on labeled practice data and write a run directory.",
    )
    practice.add_argument(
        "--lang",
        required=True,
        choices=("en", "fr", "both"),
        help="Run English, French, or both language workflows.",
    )
    practice.add_argument("--dataset-json", help="Path to dataset.posts&users.*.json for single-language runs.")
    practice.add_argument("--labels", help="Path to dataset.bots.*.txt for single-language runs.")
    practice.add_argument("--dataset-json-en", help="English dataset path for bilingual runs.")
    practice.add_argument("--labels-en", help="English labels path for bilingual runs.")
    practice.add_argument("--dataset-json-fr", help="French dataset path for bilingual runs.")
    practice.add_argument("--labels-fr", help="French labels path for bilingual runs.")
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
    practice.add_argument(
        "--aux-manifest",
        help="Optional JSON manifest describing labeled auxiliary training sources for single-language English practice runs.",
    )
    practice.add_argument(
        "--aux-weight",
        type=float,
        default=1.0,
        help="Relative fraction of each auxiliary source to retain for fit-time augmentation (0 < w <= 1).",
    )
    practice.add_argument(
        "--aux-common-features-only",
        action="store_true",
        help="Disable profile- and timing-derived dense features during mixed-source training.",
    )

    final = subparsers.add_parser(
        "final",
        help="Load trained model bundle(s), score unlabeled dataset(s), and write a final run directory.",
    )
    final.add_argument(
        "--lang",
        required=True,
        choices=("en", "fr", "both"),
        help="Run English, French, or both language workflows.",
    )
    final.add_argument("--dataset-json", help="Path to dataset.posts&users.*.json for single-language runs.")
    final.add_argument("--model", help="Path to an existing ModelBundle artifact for single-language runs.")
    final.add_argument("--dataset-json-en", help="English dataset path for bilingual runs.")
    final.add_argument("--model-en", help="English model path for bilingual runs.")
    final.add_argument("--dataset-json-fr", help="French dataset path for bilingual runs.")
    final.add_argument("--model-fr", help="French model path for bilingual runs.")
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
        if args.lang == "both":
            _run_bilingual_practice(args)
        else:
            _run_single_language_practice(args)
        return
    if args.lang == "both":
        _run_bilingual_final(args)
        return
    _run_single_language_final(args)


def _run_single_language_practice(args: argparse.Namespace) -> None:
    if not args.dataset_json or not args.labels:
        raise ValueError("Single-language practice runs require --dataset-json and --labels.")
    if (args.aux_weight != 1.0 or args.aux_common_features_only) and not args.aux_manifest:
        raise ValueError("--aux-weight and --aux-common-features-only require --aux-manifest.")
    log_status(f"Loading practice dataset from {args.dataset_json}.")
    dataset = load_dataset(args.dataset_json, labels_path=args.labels, expected_lang=args.lang)
    auxiliary_sources = (
        load_auxiliary_sources(args.aux_manifest, expected_lang=args.lang)
        if args.aux_manifest
        else ()
    )
    if auxiliary_sources:
        log_status(
            f"Loaded {len(auxiliary_sources)} auxiliary source(s): "
            + ", ".join(
                f"{source.name} ({len(source.dataset.accounts)} accounts)"
                for source in auxiliary_sources
            )
        )
    ensure_unique_account_ids(dataset, auxiliary_sources)
    slug = args.team_name or f"practice-dataset-{dataset.dataset_id}"
    run_dir = make_run_directory(args.run_dir, dataset.lang, slug)
    log_status(f"Created practice run directory {run_dir}.")

    result = _materialize_practice_language_run(
        dataset=dataset,
        labels_path=args.labels,
        auxiliary_sources=auxiliary_sources,
        team_name=args.team_name,
        run_dir=run_dir,
        folds=args.folds,
        auxiliary_weight=args.aux_weight,
        auxiliary_common_features_only=args.aux_common_features_only,
    )
    print_json({"run_dir": str(run_dir), **result})


def _run_single_language_final(args: argparse.Namespace) -> None:
    if not args.dataset_json or not args.model:
        raise ValueError("Single-language final runs require --dataset-json and --model.")
    log_status(f"Loading saved model from {args.model}.")
    bundle = load_model_bundle(args.model)
    log_status(f"Loading final dataset from {args.dataset_json}.")
    dataset = load_dataset(args.dataset_json, expected_lang=bundle.lang)
    run_dir = make_run_directory(args.run_dir, dataset.lang, args.team_name)
    log_status(f"Created final run directory {run_dir}.")

    result = _materialize_final_language_run(
        dataset=dataset,
        bundle=bundle,
        source_model=args.model,
        team_name=args.team_name,
        run_dir=run_dir,
    )
    print_json({"run_dir": str(run_dir), **result})


def _run_bilingual_practice(args: argparse.Namespace) -> None:
    if not all([args.dataset_json_en, args.labels_en, args.dataset_json_fr, args.labels_fr]):
        raise ValueError(
            "Bilingual practice runs require --dataset-json-en, --labels-en, --dataset-json-fr, and --labels-fr."
        )
    if args.aux_manifest:
        raise ValueError("Bilingual practice runs do not support --aux-manifest in this v1 integration.")
    if args.aux_weight != 1.0 or args.aux_common_features_only:
        raise ValueError(
            "Bilingual practice runs do not support --aux-weight or --aux-common-features-only in this v1 integration."
        )
    run_dir = make_run_directory(args.run_dir, "both", args.team_name or "bilingual-practice")
    log_status(f"Created bilingual practice run directory {run_dir}.")
    language_bar = ProgressBar("Bilingual practice languages", 2)

    en_dataset = load_dataset(args.dataset_json_en, labels_path=args.labels_en, expected_lang="en")
    fr_dataset = load_dataset(args.dataset_json_fr, labels_path=args.labels_fr, expected_lang="fr")
    log_status("Starting English practice workflow.")
    en_result = _materialize_practice_language_run(
        dataset=en_dataset,
        labels_path=args.labels_en,
        auxiliary_sources=(),
        team_name=args.team_name,
        run_dir=ensure_subdir(run_dir, "en"),
        folds=args.folds,
        auxiliary_weight=1.0,
        auxiliary_common_features_only=False,
    )
    language_bar.update(detail="english complete")
    log_status("Starting French practice workflow.")
    fr_result = _materialize_practice_language_run(
        dataset=fr_dataset,
        labels_path=args.labels_fr,
        auxiliary_sources=(),
        team_name=args.team_name,
        run_dir=ensure_subdir(run_dir, "fr"),
        folds=args.folds,
        auxiliary_weight=1.0,
        auxiliary_common_features_only=False,
    )
    language_bar.update(detail="french complete")
    language_bar.close("complete")

    summary = _bilingual_summary_payload(
        run_dir=run_dir,
        mode="practice",
        en_result=en_result,
        fr_result=fr_result,
    )
    summary_path = run_dir / "summary.json"
    write_json_file(summary, summary_path)
    log_status(f"Wrote bilingual practice summary to {summary_path}.")
    print_json(summary)


def _run_bilingual_final(args: argparse.Namespace) -> None:
    if not all([args.dataset_json_en, args.model_en, args.dataset_json_fr, args.model_fr]):
        raise ValueError(
            "Bilingual final runs require --dataset-json-en, --model-en, --dataset-json-fr, and --model-fr."
        )
    run_dir = make_run_directory(args.run_dir, "both", args.team_name)
    log_status(f"Created bilingual final run directory {run_dir}.")
    language_bar = ProgressBar("Bilingual final languages", 2)

    en_bundle = load_model_bundle(args.model_en)
    fr_bundle = load_model_bundle(args.model_fr)
    en_dataset = load_dataset(args.dataset_json_en, expected_lang="en")
    fr_dataset = load_dataset(args.dataset_json_fr, expected_lang="fr")
    log_status("Scoring English final dataset.")
    en_result = _materialize_final_language_run(
        dataset=en_dataset,
        bundle=en_bundle,
        source_model=args.model_en,
        team_name=args.team_name,
        run_dir=ensure_subdir(run_dir, "en"),
    )
    language_bar.update(detail="english complete")
    log_status("Scoring French final dataset.")
    fr_result = _materialize_final_language_run(
        dataset=fr_dataset,
        bundle=fr_bundle,
        source_model=args.model_fr,
        team_name=args.team_name,
        run_dir=ensure_subdir(run_dir, "fr"),
    )
    language_bar.update(detail="french complete")
    language_bar.close("complete")

    summary = _bilingual_summary_payload(
        run_dir=run_dir,
        mode="final",
        en_result=en_result,
        fr_result=fr_result,
    )
    summary_path = run_dir / "summary.json"
    write_json_file(summary, summary_path)
    log_status(f"Wrote bilingual final summary to {summary_path}.")
    print_json(summary)


def _materialize_practice_language_run(
    *,
    dataset,
    labels_path: str,
    auxiliary_sources,
    team_name: str | None,
    run_dir: Path,
    folds: int,
    auxiliary_weight: float,
    auxiliary_common_features_only: bool,
) -> dict[str, object]:
    log_status(
        f"Training practice model for lang={dataset.lang} dataset_id={dataset.dataset_id} "
        f"accounts={len(dataset.accounts)}."
    )
    bundle = train_model_bundle(
        dataset,
        model_type="auto",
        n_splits=folds,
        auxiliary_sources=auxiliary_sources,
        auxiliary_weight=auxiliary_weight,
        auxiliary_common_features_only=auxiliary_common_features_only,
    )
    model_path = run_dir / "best-model.joblib"
    selection_report_path = run_dir / "selection-report.json"
    evaluation_report_path = run_dir / "evaluation-report.json"
    save_model_bundle(bundle, model_path)
    log_status(f"Saved best model to {model_path}.")

    artifacts = {
        "best_model": str(model_path),
        "selection_report": str(selection_report_path),
        "evaluation_report": str(evaluation_report_path),
    }
    if team_name:
        submission_path = run_dir / default_submission_path(team_name, bundle.lang)
        artifacts["submission"] = str(submission_path)

    selection_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "labels_path": str(Path(labels_path)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "metric_summary": bundle.metric_summary,
        "candidate_summaries": bundle.candidate_summaries,
        "artifacts": artifacts,
    }
    write_json_file(selection_report, selection_report_path)
    log_status(f"Wrote selection report to {selection_report_path}.")

    if team_name:
        write_detection_file(predict_bot_ids(bundle, dataset), submission_path)
        log_status(f"Wrote practice detections to {submission_path}.")

    refit_evaluation = evaluate_model_bundle(bundle, dataset)
    evaluation_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "labels_path": str(Path(labels_path)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "selected_holdout": bundle.metric_summary.get("selected_holdout"),
        "refit_primary_dataset_evaluation": refit_evaluation,
        "artifacts": artifacts,
    }
    write_json_file(evaluation_report, evaluation_report_path)
    log_status(f"Wrote evaluation report to {evaluation_report_path}.")

    return {
        "dataset_id": dataset.dataset_id,
        "lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "labels_path": str(Path(labels_path)),
        "selected_model_type": bundle.selected_model_type,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "metric_summary": bundle.metric_summary,
        "candidate_summaries": bundle.candidate_summaries,
        "artifacts": artifacts,
    }


def _materialize_final_language_run(
    *,
    dataset,
    bundle,
    source_model: str,
    team_name: str,
    run_dir: Path,
) -> dict[str, object]:
    model_path = run_dir / "best-model.joblib"
    selection_report_path = run_dir / "selection-report.json"
    prediction_report_path = run_dir / "prediction-report.json"
    submission_path = run_dir / default_submission_path(team_name, bundle.lang)
    save_model_bundle(bundle, model_path)
    log_status(f"Copied selected model to {model_path}.")

    artifacts = {
        "best_model": str(model_path),
        "selection_report": str(selection_report_path),
        "prediction_report": str(prediction_report_path),
        "submission": str(submission_path),
    }
    selection_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "source_model": str(Path(source_model)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "metric_summary": bundle.metric_summary,
        "candidate_summaries": bundle.candidate_summaries,
        "artifacts": artifacts,
    }
    write_json_file(selection_report, selection_report_path)
    log_status(f"Wrote selection report to {selection_report_path}.")

    bot_ids = predict_bot_ids(bundle, dataset)
    write_detection_file(bot_ids, submission_path)
    log_status(f"Wrote detections to {submission_path}.")

    prediction_report = {
        "dataset_id": dataset.dataset_id,
        "dataset_lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "source_model": str(Path(source_model)),
        "selected_model_type": bundle.selected_model_type,
        "selection_rule_version": bundle.selection_rule_version,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "predicted_positive_count": len(bot_ids),
        "artifacts": artifacts,
    }
    write_json_file(prediction_report, prediction_report_path)
    log_status(f"Wrote prediction report to {prediction_report_path}.")

    return {
        "dataset_id": dataset.dataset_id,
        "lang": dataset.lang,
        "dataset_json": dataset.source_path,
        "source_model": str(Path(source_model)),
        "selected_model_type": bundle.selected_model_type,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "predicted_positive_count": len(bot_ids),
        "artifacts": artifacts,
    }


def _bilingual_summary_payload(
    *,
    run_dir: Path,
    mode: str,
    en_result: dict[str, object],
    fr_result: dict[str, object],
) -> dict[str, object]:
    return {
        "run_dir": str(run_dir),
        "mode": mode,
        "lang": "both",
        "languages": {
            "en": en_result,
            "fr": fr_result,
        },
        "artifacts": {
            "summary": str(run_dir / "summary.json"),
            "en_dir": str(run_dir / "en"),
            "fr_dir": str(run_dir / "fr"),
        },
    }


if __name__ == "__main__":
    main()
