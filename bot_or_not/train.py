from __future__ import annotations

import argparse

from .data import load_dataset
from .io_utils import print_json, save_model_bundle
from .modeling import TRAIN_MODEL_TYPES, train_model_bundle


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
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = load_dataset(args.dataset_json, labels_path=args.labels, expected_lang=args.lang)
    bundle = train_model_bundle(
        dataset,
        model_type=args.model_type,
        n_splits=args.folds,
    )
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
    }
    print_json(summary)


if __name__ == "__main__":
    main()
