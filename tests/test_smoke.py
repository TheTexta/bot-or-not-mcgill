from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_JSON_EN = ROOT / "data" / "official" / "english" / "dataset.posts&users.30.json"
LABELS_EN = ROOT / "data" / "official" / "english" / "dataset.bots.30.txt"
DATASET_JSON_FR = ROOT / "data" / "official" / "french" / "dataset.posts&users.31.json"
LABELS_FR = ROOT / "data" / "official" / "french" / "dataset.bots.31.txt"
SUPPORTED_MODEL_TYPES = {"logistic", "histgb"}


def test_train_predict_and_evaluate_smoke_en(tmp_path: Path) -> None:
    model_path = tmp_path / "english-model.joblib"
    output_path = tmp_path / "smoke-team.detections.en.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)

    train_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.train",
        "--dataset-json",
        str(DATASET_JSON_EN),
        "--labels",
        str(LABELS_EN),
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
    assert train_payload["selected_model_type"] in SUPPORTED_MODEL_TYPES
    assert set(train_payload["candidate_summaries"]) == {"logistic", "histgb"}
    assert train_payload["metric_summary"]["selected_model_type"] == train_payload["selected_model_type"]
    assert "utility" in train_payload["metric_summary"]["selected_cv"]["overall"]

    predict_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.predict",
        "--dataset-json",
        str(DATASET_JSON_EN),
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
        user["id"] for user in json.loads(DATASET_JSON_EN.read_text(encoding="utf-8"))["users"]
    }
    assert all(line for line in output_lines)
    assert all(line in dataset_user_ids for line in output_lines)

    evaluate_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.evaluate",
        "--dataset-json",
        str(DATASET_JSON_EN),
        "--labels",
        str(LABELS_EN),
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
    assert evaluation["selected_model_type"] == train_payload["selected_model_type"]
    assert "utility" in evaluation


def test_train_predict_and_evaluate_smoke_fr(tmp_path: Path) -> None:
    model_path = tmp_path / "french-model.joblib"
    output_path = tmp_path / "smoke-team.detections.fr.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)

    train_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.train",
        "--dataset-json",
        str(DATASET_JSON_FR),
        "--labels",
        str(LABELS_FR),
        "--lang",
        "fr",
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
    assert train_payload["selected_model_type"] in SUPPORTED_MODEL_TYPES
    assert set(train_payload["candidate_summaries"]) == {"logistic", "histgb"}
    assert train_payload["metric_summary"]["selected_model_type"] == train_payload["selected_model_type"]
    assert "utility" in train_payload["metric_summary"]["selected_cv"]["overall"]

    predict_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.predict",
        "--dataset-json",
        str(DATASET_JSON_FR),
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
        user["id"] for user in json.loads(DATASET_JSON_FR.read_text(encoding="utf-8"))["users"]
    }
    assert all(line for line in output_lines)
    assert all(line in dataset_user_ids for line in output_lines)

    evaluate_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.evaluate",
        "--dataset-json",
        str(DATASET_JSON_FR),
        "--labels",
        str(LABELS_FR),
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
    assert evaluation["dataset_id"] == 31
    assert evaluation["dataset_lang"] == "fr"
    assert evaluation["selected_model_type"] == train_payload["selected_model_type"]
    assert "utility" in evaluation


def test_compete_practice_and_final_smoke_en(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    runs_root = tmp_path / "runs"

    practice_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "practice",
        "--lang",
        "en",
        "--dataset-json",
        str(DATASET_JSON_EN),
        "--labels",
        str(LABELS_EN),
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
    assert practice_payload["selected_model_type"] in SUPPORTED_MODEL_TYPES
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
        "--lang",
        "en",
        "--dataset-json",
        str(DATASET_JSON_EN),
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
    assert final_payload["selected_model_type"] == practice_payload["selected_model_type"]
    assert (final_run_dir / "best-model.joblib").exists()
    assert (final_run_dir / "selection-report.json").exists()
    assert (final_run_dir / "prediction-report.json").exists()
    final_submission = final_run_dir / "smoke-team-final.detections.en.txt"
    assert final_submission.exists()

    output_lines = final_submission.read_text(encoding="utf-8").splitlines()
    dataset_user_ids = {
        user["id"] for user in json.loads(DATASET_JSON_EN.read_text(encoding="utf-8"))["users"]
    }
    assert all(line in dataset_user_ids for line in output_lines)


def test_compete_practice_and_final_smoke_fr(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    runs_root = tmp_path / "runs"

    practice_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "practice",
        "--lang",
        "fr",
        "--dataset-json",
        str(DATASET_JSON_FR),
        "--labels",
        str(LABELS_FR),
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
    assert practice_payload["lang"] == "fr"
    assert (practice_run_dir / "best-model.joblib").exists()
    assert (practice_run_dir / "selection-report.json").exists()
    assert (practice_run_dir / "evaluation-report.json").exists()
    practice_submission = practice_run_dir / "smoke-team.detections.fr.txt"
    assert practice_submission.exists()

    final_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "final",
        "--lang",
        "fr",
        "--dataset-json",
        str(DATASET_JSON_FR),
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
    assert final_payload["lang"] == "fr"
    assert (final_run_dir / "best-model.joblib").exists()
    assert (final_run_dir / "selection-report.json").exists()
    assert (final_run_dir / "prediction-report.json").exists()
    final_submission = final_run_dir / "smoke-team-final.detections.fr.txt"
    assert final_submission.exists()

    output_lines = final_submission.read_text(encoding="utf-8").splitlines()
    dataset_user_ids = {
        user["id"] for user in json.loads(DATASET_JSON_FR.read_text(encoding="utf-8"))["users"]
    }
    assert all(line in dataset_user_ids for line in output_lines)


def test_compete_practice_and_final_smoke_both(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    runs_root = tmp_path / "runs"

    practice_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "practice",
        "--lang",
        "both",
        "--dataset-json-en",
        str(DATASET_JSON_EN),
        "--labels-en",
        str(LABELS_EN),
        "--dataset-json-fr",
        str(DATASET_JSON_FR),
        "--labels-fr",
        str(LABELS_FR),
        "--team-name",
        "smoke-team",
        "--run-dir",
        str(runs_root),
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
    assert practice_payload["lang"] == "both"
    assert (practice_run_dir / "summary.json").exists()
    assert (practice_run_dir / "en" / "best-model.joblib").exists()
    assert (practice_run_dir / "fr" / "best-model.joblib").exists()
    assert (practice_run_dir / "en" / "selection-report.json").exists()
    assert (practice_run_dir / "fr" / "selection-report.json").exists()
    assert (practice_run_dir / "en" / "evaluation-report.json").exists()
    assert (practice_run_dir / "fr" / "evaluation-report.json").exists()
    assert (practice_run_dir / "en" / "smoke-team.detections.en.txt").exists()
    assert (practice_run_dir / "fr" / "smoke-team.detections.fr.txt").exists()

    final_cmd = [
        sys.executable,
        "-m",
        "bot_or_not.compete",
        "final",
        "--lang",
        "both",
        "--dataset-json-en",
        str(DATASET_JSON_EN),
        "--model-en",
        str(practice_run_dir / "en" / "best-model.joblib"),
        "--dataset-json-fr",
        str(DATASET_JSON_FR),
        "--model-fr",
        str(practice_run_dir / "fr" / "best-model.joblib"),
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
    assert final_payload["lang"] == "both"
    assert (final_run_dir / "summary.json").exists()
    assert (final_run_dir / "en" / "prediction-report.json").exists()
    assert (final_run_dir / "fr" / "prediction-report.json").exists()
    assert (final_run_dir / "en" / "smoke-team-final.detections.en.txt").exists()
    assert (final_run_dir / "fr" / "smoke-team-final.detections.fr.txt").exists()
