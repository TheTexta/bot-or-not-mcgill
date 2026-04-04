from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .data import (
    CompetitionLanguageData,
    DatasetValidationError,
    describe_labeled_sources,
    discover_competition_language_data,
    discover_root_final_dataset_json,
    ensure_disjoint_datasets,
    ensure_unique_account_ids,
    load_auxiliary_sources,
    load_dataset,
)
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

PAN_SWEEP_WEIGHTS = (0.1, 0.25, 0.5)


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
    final.add_argument(
        "--dataset-json",
        help=(
            "Optional path to dataset.posts&users.*.json for single-language runs. "
            "If omitted, the command auto-discovers a root-level final dataset for the requested language."
        ),
    )
    final.add_argument("--model", help="Path to an existing ModelBundle artifact for single-language runs.")
    final.add_argument(
        "--dataset-json-en",
        help=(
            "Optional English dataset path for bilingual runs. "
            "If omitted, the command auto-discovers a root-level English final dataset."
        ),
    )
    final.add_argument("--model-en", help="English model path for bilingual runs.")
    final.add_argument(
        "--dataset-json-fr",
        help=(
            "Optional French dataset path for bilingual runs. "
            "If omitted, the command auto-discovers a root-level French final dataset."
        ),
    )
    final.add_argument("--model-fr", help="French model path for bilingual runs.")
    final.add_argument("--team-name", required=True, help="Team name used in the final detections file.")
    final.add_argument(
        "--run-dir",
        required=True,
        help="Base directory under which a timestamped run folder will be created.",
    )

    optimize = subparsers.add_parser(
        "optimize",
        help="Train official-first models and score the labeled practice dataset as external evaluation.",
    )
    optimize.add_argument(
        "--lang",
        required=True,
        choices=("en", "fr", "both"),
        help="Run English, French, or both language optimize workflows.",
    )
    optimize.add_argument(
        "--data-root",
        default="data",
        help="Base data directory containing official, practice, and self_collected splits.",
    )
    optimize.add_argument(
        "--run-dir",
        required=True,
        help="Base directory under which a timestamped run folder will be created.",
    )
    optimize.add_argument(
        "--folds",
        type=int,
        default=3,
        help="Fallback stratified fold count when grouped official validation is unavailable.",
    )
    optimize.add_argument(
        "--pan-sweep",
        action="store_true",
        help="For English optimize runs, evaluate PAN 2019 auxiliary weights 0.1, 0.25, and 0.5.",
    )
    optimize.add_argument(
        "--pan-manifest",
        help="Optional override for the English PAN auxiliary manifest used with --pan-sweep.",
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
    if args.command == "optimize":
        if args.pan_manifest and not args.pan_sweep:
            raise ValueError("--pan-manifest requires --pan-sweep.")
        if args.lang == "fr" and args.pan_sweep:
            raise ValueError("--pan-sweep is supported only for English or bilingual optimize runs.")
        if args.lang == "both":
            _run_bilingual_optimize(args)
        else:
            _run_single_language_optimize(args)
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
    if not args.model:
        raise ValueError("Single-language final runs require --model.")
    log_status(f"Loading saved model from {args.model}.")
    bundle = load_model_bundle(args.model)
    dataset_json = args.dataset_json or _discover_final_dataset_json(lang=args.lang)
    log_status(f"Loading final dataset from {dataset_json}.")
    dataset = load_dataset(dataset_json, expected_lang=bundle.lang)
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


def _run_single_language_optimize(args: argparse.Namespace) -> None:
    competition_data = discover_competition_language_data(args.data_root, lang=args.lang)
    run_dir = make_run_directory(args.run_dir, args.lang, "official-first-optimize")
    log_status(f"Created optimize run directory {run_dir}.")
    result = _materialize_optimize_language_run(
        competition_data=competition_data,
        data_root=Path(args.data_root),
        run_dir=run_dir,
        fallback_folds=args.folds,
        pan_sweep=bool(args.pan_sweep),
        pan_manifest=args.pan_manifest,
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
    if not all([args.model_en, args.model_fr]):
        raise ValueError("Bilingual final runs require --model-en and --model-fr.")
    run_dir = make_run_directory(args.run_dir, "both", args.team_name)
    log_status(f"Created bilingual final run directory {run_dir}.")
    language_bar = ProgressBar("Bilingual final languages", 2)

    en_bundle = load_model_bundle(args.model_en)
    fr_bundle = load_model_bundle(args.model_fr)
    en_dataset_json = args.dataset_json_en or _discover_final_dataset_json(lang="en")
    fr_dataset_json = args.dataset_json_fr or _discover_final_dataset_json(lang="fr")
    en_dataset = load_dataset(en_dataset_json, expected_lang="en")
    fr_dataset = load_dataset(fr_dataset_json, expected_lang="fr")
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


def _run_bilingual_optimize(args: argparse.Namespace) -> None:
    run_dir = make_run_directory(args.run_dir, "both", "official-first-optimize")
    log_status(f"Created bilingual optimize run directory {run_dir}.")
    language_bar = ProgressBar("Bilingual optimize languages", 2)

    en_data = discover_competition_language_data(args.data_root, lang="en")
    fr_data = discover_competition_language_data(args.data_root, lang="fr")

    log_status("Starting English optimize workflow.")
    en_result = _materialize_optimize_language_run(
        competition_data=en_data,
        data_root=Path(args.data_root),
        run_dir=ensure_subdir(run_dir, "en"),
        fallback_folds=args.folds,
        pan_sweep=bool(args.pan_sweep),
        pan_manifest=args.pan_manifest,
    )
    language_bar.update(detail="english complete")

    log_status("Starting French optimize workflow.")
    fr_result = _materialize_optimize_language_run(
        competition_data=fr_data,
        data_root=Path(args.data_root),
        run_dir=ensure_subdir(run_dir, "fr"),
        fallback_folds=args.folds,
        pan_sweep=False,
        pan_manifest=None,
    )
    language_bar.update(detail="french complete")
    language_bar.close("complete")

    summary = _bilingual_summary_payload(
        run_dir=run_dir,
        mode="optimize",
        en_result=en_result,
        fr_result=fr_result,
    )
    summary_path = run_dir / "summary.json"
    write_json_file(summary, summary_path)
    log_status(f"Wrote bilingual optimize summary to {summary_path}.")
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


def _materialize_optimize_language_run(
    *,
    competition_data: CompetitionLanguageData,
    data_root: Path,
    run_dir: Path,
    fallback_folds: int,
    pan_sweep: bool,
    pan_manifest: str | None,
) -> dict[str, object]:
    official_source_ids = [source.dataset.dataset_id for source in competition_data.official_sources]
    log_status(
        f"Optimizing lang={competition_data.lang} "
        f"official_dataset_ids={official_source_ids} "
        f"practice_dataset_id={competition_data.practice_source.dataset.dataset_id}."
    )

    baseline_trial = _run_optimize_trial(
        trial_name="official_only",
        competition_data=competition_data,
        fallback_folds=fallback_folds,
        auxiliary_sources=(),
        auxiliary_weight=1.0,
        auxiliary_common_features_only=False,
    )
    selected_trial = baseline_trial
    aux_sweep_report: dict[str, object] | None = None

    if pan_sweep:
        pan_sources = _load_pan_auxiliary_sources(
            data_root=data_root,
            manifest_override=pan_manifest,
        )
        ensure_disjoint_datasets(
            [
                *(source.dataset for source in competition_data.official_sources),
                competition_data.practice_source.dataset,
                *(source.dataset for source in pan_sources),
            ]
        )
        sweep_trials = [
            _run_optimize_trial(
                trial_name=f"pan_aux_weight_{weight:g}",
                competition_data=competition_data,
                fallback_folds=fallback_folds,
                auxiliary_sources=pan_sources,
                auxiliary_weight=weight,
                auxiliary_common_features_only=True,
            )
            for weight in PAN_SWEEP_WEIGHTS
        ]
        promoted_trials = [
            trial
            for trial in sweep_trials
            if _is_promotable_pan_trial(baseline_trial=baseline_trial, candidate_trial=trial)
        ]
        if promoted_trials:
            selected_trial = max(promoted_trials, key=_optimize_trial_selection_key)
        aux_sweep_report = {
            "enabled": True,
            "manifest": _resolve_pan_manifest_path(data_root, pan_manifest),
            "baseline_trial": _optimize_trial_summary(baseline_trial),
            "promoted_trial_name": None
            if selected_trial["trial_name"] == baseline_trial["trial_name"]
            else str(selected_trial["trial_name"]),
            "trials": [
                {
                    **_optimize_trial_summary(trial),
                    "promotable": _is_promotable_pan_trial(
                        baseline_trial=baseline_trial,
                        candidate_trial=trial,
                    ),
                }
                for trial in sweep_trials
            ],
        }

    model_path = run_dir / "best-model.joblib"
    selection_report_path = run_dir / "selection-report.json"
    practice_report_path = run_dir / "practice-evaluation-report.json"
    artifacts = {
        "best_model": str(model_path),
        "selection_report": str(selection_report_path),
        "practice_evaluation_report": str(practice_report_path),
    }
    if aux_sweep_report is not None:
        artifacts["aux_sweep_report"] = str(run_dir / "aux-sweep-report.json")

    save_model_bundle(selected_trial["bundle"], model_path)
    log_status(f"Saved optimized model to {model_path}.")

    selection_report = {
        "mode": "optimize",
        "lang": competition_data.lang,
        "optimization_policy": "official_first",
        "official_sources": describe_labeled_sources(competition_data.official_sources),
        "practice_source": describe_labeled_sources([competition_data.practice_source])[0],
        "selected_trial": _optimize_trial_summary(selected_trial),
        "baseline_trial": _optimize_trial_summary(baseline_trial),
        "selected_model_type": selected_trial["bundle"].selected_model_type,
        "selection_rule_version": selected_trial["bundle"].selection_rule_version,
        "threshold": selected_trial["bundle"].threshold,
        "training_dataset_ids": list(selected_trial["bundle"].training_dataset_ids),
        "candidate_summaries": selected_trial["bundle"].candidate_summaries,
        "metric_summary": selected_trial["bundle"].metric_summary,
        "artifacts": artifacts,
    }
    if aux_sweep_report is not None:
        selection_report["aux_sweep_report"] = aux_sweep_report
    write_json_file(selection_report, selection_report_path)
    log_status(f"Wrote optimize selection report to {selection_report_path}.")

    practice_report = {
        "mode": "optimize",
        "lang": competition_data.lang,
        "official_sources": describe_labeled_sources(competition_data.official_sources),
        "practice_source": describe_labeled_sources([competition_data.practice_source])[0],
        "selected_trial": _optimize_trial_summary(selected_trial),
        "baseline_trial": _optimize_trial_summary(baseline_trial),
        "practice_evaluation": selected_trial["practice_evaluation"],
        "artifacts": artifacts,
    }
    write_json_file(practice_report, practice_report_path)
    log_status(f"Wrote optimize practice evaluation report to {practice_report_path}.")

    if aux_sweep_report is not None:
        aux_sweep_path = Path(artifacts["aux_sweep_report"])
        write_json_file(aux_sweep_report, aux_sweep_path)
        log_status(f"Wrote auxiliary sweep report to {aux_sweep_path}.")

    return {
        "lang": competition_data.lang,
        "mode": "optimize",
        "official_dataset_ids": official_source_ids,
        "practice_dataset_id": competition_data.practice_source.dataset.dataset_id,
        "selected_trial": _optimize_trial_summary(selected_trial),
        "selected_model_type": selected_trial["bundle"].selected_model_type,
        "threshold": selected_trial["bundle"].threshold,
        "training_dataset_ids": list(selected_trial["bundle"].training_dataset_ids),
        "practice_evaluation": selected_trial["practice_evaluation"],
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


def _run_optimize_trial(
    *,
    trial_name: str,
    competition_data: CompetitionLanguageData,
    fallback_folds: int,
    auxiliary_sources,
    auxiliary_weight: float,
    auxiliary_common_features_only: bool,
) -> dict[str, Any]:
    use_grouped_validation = competition_data.grouped_validation_fold_ids is not None
    bundle = train_model_bundle(
        competition_data.official_dataset,
        model_type="auto",
        n_splits=len(competition_data.grouped_validation_dataset_ids) or fallback_folds,
        auxiliary_sources=auxiliary_sources,
        primary_holdout_fraction=0.0 if use_grouped_validation else 0.2,
        auxiliary_weight=auxiliary_weight,
        auxiliary_common_features_only=auxiliary_common_features_only,
        validation_fold_ids=competition_data.grouped_validation_fold_ids,
        validation_fold_dataset_ids=competition_data.grouped_validation_dataset_ids,
        primary_training_dataset_ids=tuple(
            source.dataset.dataset_id for source in competition_data.official_sources
        ),
    )
    practice_evaluation = evaluate_model_bundle(bundle, competition_data.practice_source.dataset)
    return {
        "trial_name": trial_name,
        "bundle": bundle,
        "practice_evaluation": practice_evaluation,
        "auxiliary_weight": float(auxiliary_weight),
        "auxiliary_common_features_only": bool(auxiliary_common_features_only),
    }


def _load_pan_auxiliary_sources(
    *,
    data_root: Path,
    manifest_override: str | None,
):
    manifest_path = Path(_resolve_pan_manifest_path(data_root, manifest_override))
    if not manifest_path.exists():
        raise DatasetValidationError(
            f"PAN sweep requested but the manifest does not exist: {manifest_path}"
        )
    try:
        return load_auxiliary_sources(manifest_path, expected_lang="en")
    except FileNotFoundError as exc:
        missing_path = Path(exc.filename) if exc.filename else manifest_path
        raise DatasetValidationError(
            f"PAN sweep requested but a required normalized PAN file is missing: {missing_path}"
        ) from exc


def _resolve_pan_manifest_path(data_root: Path, manifest_override: str | None) -> str:
    if manifest_override:
        return str(Path(manifest_override))
    return str(data_root / "self_collected" / "english" / "aux-manifest.pan19-en.json")


def _is_promotable_pan_trial(
    *,
    baseline_trial: dict[str, Any],
    candidate_trial: dict[str, Any],
) -> bool:
    baseline_practice = baseline_trial["practice_evaluation"]
    candidate_practice = candidate_trial["practice_evaluation"]
    baseline_official = _bundle_selected_overall(baseline_trial["bundle"])
    candidate_official = _bundle_selected_overall(candidate_trial["bundle"])
    return (
        int(candidate_practice["utility"]) > int(baseline_practice["utility"])
        and int(candidate_practice["fp"]) <= int(baseline_practice["fp"])
        and int(candidate_official["utility"]) >= int(baseline_official["utility"])
    )


def _optimize_trial_selection_key(trial: dict[str, Any]) -> tuple[float, float, float, float]:
    practice_evaluation = trial["practice_evaluation"]
    official_summary = _bundle_selected_overall(trial["bundle"])
    return (
        float(practice_evaluation["utility"]),
        -float(practice_evaluation["fp"]),
        float(official_summary["utility"]),
        -float(trial["auxiliary_weight"]),
    )


def _optimize_trial_summary(trial: dict[str, Any]) -> dict[str, object]:
    bundle = trial["bundle"]
    return {
        "trial_name": str(trial["trial_name"]),
        "selected_model_type": bundle.selected_model_type,
        "threshold": bundle.threshold,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "official_validation": _bundle_selected_overall(bundle),
        "practice_evaluation": trial["practice_evaluation"],
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
        "auxiliary_policy": bundle.metric_summary.get("auxiliary_policy"),
        "auxiliary_weight": float(trial["auxiliary_weight"]),
        "auxiliary_common_features_only": bool(trial["auxiliary_common_features_only"]),
    }


def _bundle_selected_overall(bundle) -> dict[str, object]:
    selected_overall = bundle.metric_summary.get("selected_overall")
    if isinstance(selected_overall, dict):
        return selected_overall

    selected_cv = bundle.metric_summary.get("selected_cv")
    if isinstance(selected_cv, dict):
        overall = selected_cv.get("overall")
        if isinstance(overall, dict):
            return overall

    selected_candidate = bundle.candidate_summaries.get(bundle.selected_model_type, {})
    overall = selected_candidate.get("overall")
    if isinstance(overall, dict):
        return overall

    return {"utility": 0, "fp": 0}


def _discover_final_dataset_json(*, lang: str) -> str:
    discovered_path = discover_root_final_dataset_json(Path.cwd(), lang=lang)
    log_status(
        f"Auto-discovered root final dataset for lang={lang} at {discovered_path}."
    )
    return discovered_path


if __name__ == "__main__":
    main()
