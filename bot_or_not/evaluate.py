from __future__ import annotations

import argparse

from .data import load_dataset
from .io_utils import load_model_bundle, print_json
from .modeling import evaluate_model_bundle
from .progress import log_status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a saved bot detection model bundle.")
    parser.add_argument("--dataset-json", required=True, help="Path to dataset.posts&users.*.json")
    parser.add_argument("--labels", required=True, help="Path to dataset.bots.*.txt")
    parser.add_argument("--model", required=True, help="Path to a serialized ModelBundle.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    log_status(f"Loading model from {args.model}.")
    bundle = load_model_bundle(args.model)
    log_status(f"Loading labeled evaluation dataset from {args.dataset_json}.")
    dataset = load_dataset(args.dataset_json, labels_path=args.labels, expected_lang=bundle.lang)
    evaluation = evaluate_model_bundle(bundle, dataset)
    print_json(evaluation)


if __name__ == "__main__":
    main()

