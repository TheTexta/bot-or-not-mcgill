from __future__ import annotations

import argparse

from .data import load_dataset
from .io_utils import default_submission_path, load_model_bundle, print_json, write_detection_file
from .modeling import predict_bot_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict bot ids and write a competition submission file.")
    parser.add_argument("--dataset-json", required=True, help="Path to dataset.posts&users.*.json")
    parser.add_argument("--model", required=True, help="Path to a serialized ModelBundle.")
    parser.add_argument("--team-name", required=True, help="Team name used in the submission file name.")
    parser.add_argument(
        "--output",
        help="Where to write the detection file. Defaults to [team_name].detections.[lang].txt",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bundle = load_model_bundle(args.model)
    dataset = load_dataset(args.dataset_json, expected_lang=bundle.lang)
    output_path = args.output or str(default_submission_path(args.team_name, bundle.lang))
    bot_ids = predict_bot_ids(bundle, dataset)
    write_detection_file(bot_ids, output_path)
    print_json(
        {
            "output": output_path,
            "lang": bundle.lang,
            "selected_model_type": bundle.selected_model_type,
            "threshold": bundle.threshold,
            "predicted_positive_count": len(bot_ids),
        }
    )


if __name__ == "__main__":
    main()
