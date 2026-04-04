from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("BOT_OR_NOT_ENABLE_LIVE_SMOKE") != "1",
    reason="Set BOT_OR_NOT_ENABLE_LIVE_SMOKE=1 to run real end-to-end smoke coverage.",
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_JSON_EN = ROOT / "data" / "practice" / "english" / "dataset.posts&users.30.json"
LABELS_EN = ROOT / "data" / "practice" / "english" / "dataset.bots.30.txt"


def test_train_predict_and_evaluate_live_smoke_en(tmp_path: Path) -> None:
    model_path = tmp_path / "english-model.joblib"
    output_path = tmp_path / "live-team.detections.en.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)

    train_run = subprocess.run(
        [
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
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    train_payload = json.loads(train_run.stdout)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bot_or_not.predict",
            "--dataset-json",
            str(DATASET_JSON_EN),
            "--model",
            str(model_path),
            "--team-name",
            "live-team",
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    evaluate_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "bot_or_not.evaluate",
            "--dataset-json",
            str(DATASET_JSON_EN),
            "--labels",
            str(LABELS_EN),
            "--model",
            str(model_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    evaluation = json.loads(evaluate_run.stdout)

    assert model_path.exists()
    assert output_path.exists()
    assert train_payload["selected_model_type"]
    assert evaluation["dataset_id"] == 30
    assert evaluation["evaluation_scope"] == "primary_dataset_refit"


def test_compete_practice_and_final_live_smoke_en(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    runs_root = tmp_path / "runs"

    practice_run = subprocess.run(
        [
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
            "live-team",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    practice_payload = json.loads(practice_run.stdout)
    practice_run_dir = Path(practice_payload["run_dir"])

    final_run = subprocess.run(
        [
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
            "live-team-final",
            "--run-dir",
            str(runs_root),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    final_payload = json.loads(final_run.stdout)
    final_run_dir = Path(final_payload["run_dir"])

    assert (practice_run_dir / "evaluation-report.json").exists()
    assert (final_run_dir / "prediction-report.json").exists()
