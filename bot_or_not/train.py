from __future__ import annotations

import argparse

from .data import ensure_unique_account_ids, load_auxiliary_sources, load_dataset
from .io_utils import print_json, save_model_bundle
from .modeling import TRAIN_MODEL_TYPES, train_model_bundle
from .progress import log_status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a bot detection model bundle.")
    parser.add_argument("--dataset-json", required=True, help="Path to dataset.posts&users.*.json")
    parser.add_argument("--labels", required=True, help="Path to dataset.bots.*.txt")
    parser.add_argument(
        "--lang",
        required=True,
        choices=("en", "fr"),
        help="Expected dataset language.",
    )
    parser.add_argument("--model-out", required=True, help="Where to save the serialized model bundle.")
    parser.add_argument(
        "--model-type",
        default="auto",
        choices=TRAIN_MODEL_TYPES,
        help="Which model track to fit and serialize. 'auto' trains all supported candidates and keeps the winner.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of stratified folds for threshold selection and CV metrics.",
    )
    parser.add_argument(
        "--aux-manifest",
        help="Optional JSON manifest describing labeled auxiliary training sources for the same language.",
    )
    parser.add_argument(
        "--aux-weight",
        type=float,
        default=1.0,
        help="Relative fraction of each auxiliary source to retain for fit-time augmentation (0 < w <= 1).",
    )
    parser.add_argument(
        "--aux-common-features-only",
        action="store_true",
        help="Disable profile- and timing-derived dense features during mixed-source training.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    log_status(f"Loading primary dataset from {args.dataset_json}.")
    dataset = load_dataset(args.dataset_json, labels_path=args.labels, expected_lang=args.lang)
    log_status(
        f"Loaded dataset id={dataset.dataset_id} lang={dataset.lang} accounts={len(dataset.accounts)}."
    )
    if (args.aux_weight != 1.0 or args.aux_common_features_only) and not args.aux_manifest:
        raise ValueError("--aux-weight and --aux-common-features-only require --aux-manifest.")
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
    log_status(
        f"Training model_type={args.model_type} folds={args.folds} output={args.model_out}."
    )
    bundle = train_model_bundle(
        dataset,
        model_type=args.model_type,
        n_splits=args.folds,
        auxiliary_sources=auxiliary_sources,
        auxiliary_weight=args.aux_weight,
        auxiliary_common_features_only=args.aux_common_features_only,
    )
    log_status(f"Saving model bundle to {args.model_out}.")
    save_model_bundle(bundle, args.model_out)
    summary = {
        "model_out": args.model_out,
        "training_dataset_ids": list(bundle.training_dataset_ids),
        "lang": bundle.lang,
        "selected_model_type": bundle.selected_model_type,
        "threshold": bundle.threshold,
        "metric_summary": bundle.metric_summary,
        "candidate_summaries": bundle.candidate_summaries,
        "selection_rule_version": bundle.selection_rule_version,
        "auxiliary_sources": list(bundle.metric_summary.get("auxiliary_sources", [])),
    }
    log_status(
        f"Training finished with selected_model_type={bundle.selected_model_type} "
        f"threshold={bundle.threshold:.3f}."
    )
    print_json(summary)


if __name__ == "__main__":
    main()
