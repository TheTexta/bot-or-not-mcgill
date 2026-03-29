from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_JSON = ROOT / "data" / "dataset.posts&users.30.json"
LABELS = ROOT / "data" / "dataset.bots.30.txt"


def test_train_predict_and_evaluate_smoke(tmp_path: Path) -> None:
    model_path = tmp_path / "english-model.joblib"
    output_path = tmp_path / "smoke-team.detections.en.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)

    train_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.train",
        "--dataset-json",
        str(DATASET_JSON),
        "--labels",
        str(LABELS),
        "--lang",
        "en",
        "--model-out",
        str(model_path),
    ]
    train_run = subprocess.run(
        train_cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    train_payload = json.loads(train_run.stdout)
    assert train_payload["threshold"] >= 0.0
    assert train_payload["selected_model_type"] == "histgb"
    assert set(train_payload["candidate_summaries"]) == {"logistic", "histgb"}
    assert train_payload["metric_summary"]["selected_cv"]["overall"]["utility"] > -132

    predict_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.predict",
        "--dataset-json",
        str(DATASET_JSON),
        "--model",
        str(model_path),
        "--team-name",
        "smoke-team",
        "--output",
        str(output_path),
    ]
    subprocess.run(
        predict_cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    output_lines = output_path.read_text(encoding="utf-8").splitlines()
    dataset_user_ids = {
        user["id"] for user in json.loads(DATASET_JSON.read_text(encoding="utf-8"))["users"]
    }
    assert all(line for line in output_lines)
    assert all(line in dataset_user_ids for line in output_lines)

    evaluate_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.evaluate",
        "--dataset-json",
        str(DATASET_JSON),
        "--labels",
        str(LABELS),
        "--model",
        str(model_path),
    ]
    evaluate_run = subprocess.run(
        evaluate_cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    evaluation = json.loads(evaluate_run.stdout)
    assert evaluation["dataset_id"] == 30
    assert evaluation["selected_model_type"] == "histgb"
    assert "utility" in evaluation


def test_compete_practice_and_final_smoke(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    runs_root = tmp_path / "runs"

    practice_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "practice",
        "--dataset-json",
        str(DATASET_JSON),
        "--labels",
        str(LABELS),
        "--lang",
        "en",
        "--run-dir",
        str(runs_root),
        "--team-name",
        "smoke-team",
    ]
    practice_run = subprocess.run(
        practice_cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    practice_payload = json.loads(practice_run.stdout)
    practice_run_dir = Path(practice_payload["run_dir"])
    assert practice_payload["selected_model_type"] == "histgb"
    assert (practice_run_dir / "best-model.joblib").exists()
    assert (practice_run_dir / "selection-report.json").exists()
    assert (practice_run_dir / "evaluation-report.json").exists()
    practice_submission = practice_run_dir / "smoke-team.detections.en.txt"
    assert practice_submission.exists()

    final_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "final",
        "--dataset-json",
        str(DATASET_JSON),
        "--model",
        str(practice_run_dir / "best-model.joblib"),
        "--team-name",
        "smoke-team-final",
        "--run-dir",
        str(runs_root),
    ]
    final_run = subprocess.run(
        final_cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    final_payload = json.loads(final_run.stdout)
    final_run_dir = Path(final_payload["run_dir"])
    assert final_payload["selected_model_type"] == "histgb"
    assert (final_run_dir / "best-model.joblib").exists()
    assert (final_run_dir / "selection-report.json").exists()
    assert (final_run_dir / "prediction-report.json").exists()
    final_submission = final_run_dir / "smoke-team-final.detections.en.txt"
    assert final_submission.exists()

    output_lines = final_submission.read_text(encoding="utf-8").splitlines()
    dataset_user_ids = {
        user["id"] for user in json.loads(DATASET_JSON.read_text(encoding="utf-8"))["users"]
    }
    assert all(line in dataset_user_ids for line in output_lines)
