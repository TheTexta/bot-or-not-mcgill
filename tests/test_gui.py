from __future__ import annotations

from pathlib import Path

import pytest

from bot_or_not.gui import (
    JobStore,
    MockRunner,
    ServerState,
    WorkflowSpec,
    WorkflowValidationError,
    _html_page,
)


def test_gui_dashboard_renders_warning_and_sections(tmp_path: Path) -> None:
    state = _make_state(tmp_path)

    body = _html_page(state)

    assert "bot-or-not localhost GUI" in body
    assert "Train" in body
    assert "Optimize" in body
    assert "Practice" in body
    assert "Final" in body
    assert "Confirm this expensive local run" in body


def test_gui_optimize_workflow_spec_builds_official_first_command(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_mapping(
        {
            "workflow": "optimize",
            "lang": "both",
            "data_root": "data",
            "run_dir": "runs",
            "folds": "3",
            "confirm_expensive": "1",
        },
        workspace=tmp_path,
        require_confirmation=True,
    )

    assert spec.workflow == "optimize"
    assert spec.command[1:4] == ("-m", "bot_or_not.compete", "optimize")
    assert "--lang" in spec.command
    assert "--data-root" in spec.command
    assert "--run-dir" in spec.command
    assert str((tmp_path / "data").resolve()) in spec.command
    assert str((tmp_path / "runs").resolve()) in spec.command


def test_gui_final_workflow_spec_omits_single_language_dataset_when_blank(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_mapping(
        {
            "workflow": "final",
            "lang": "en",
            "dataset_json": "",
            "model": "runs/en-optimize/best-model.joblib",
            "team_name": "demo-team",
            "run_dir": "runs",
            "confirm_expensive": "1",
        },
        workspace=tmp_path,
        require_confirmation=True,
    )

    assert spec.workflow == "final"
    assert "--dataset-json" not in spec.command
    assert "--model" in spec.command
    assert str((tmp_path / "runs" / "en-optimize" / "best-model.joblib").resolve()) in spec.command


def test_gui_final_workflow_spec_omits_bilingual_datasets_when_blank(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_mapping(
        {
            "workflow": "final",
            "lang": "both",
            "dataset_json_en": "",
            "model_en": "runs/en-optimize/best-model.joblib",
            "dataset_json_fr": "",
            "model_fr": "runs/fr-optimize/best-model.joblib",
            "team_name": "demo-team",
            "run_dir": "runs",
            "confirm_expensive": "1",
        },
        workspace=tmp_path,
        require_confirmation=True,
    )

    assert spec.workflow == "final"
    assert "--dataset-json-en" not in spec.command
    assert "--dataset-json-fr" not in spec.command
    assert "--model-en" in spec.command
    assert "--model-fr" in spec.command


def test_gui_rejects_invalid_bilingual_practice_aux_settings(tmp_path: Path) -> None:
    with pytest.raises(WorkflowValidationError, match="Bilingual practice does not support"):
        WorkflowSpec.from_mapping(
            {
                "workflow": "practice",
                "lang": "both",
                "dataset_json_en": "data/practice/english/dataset.posts&users.30.json",
                "labels_en": "data/practice/english/dataset.bots.30.txt",
                "dataset_json_fr": "data/practice/french/dataset.posts&users.31.json",
                "labels_fr": "data/practice/french/dataset.bots.31.txt",
                "run_dir": "runs",
                "aux_manifest": "data/self_collected/english/aux-manifest.pan19-en.json",
                "confirm_expensive": "1",
            },
            workspace=tmp_path,
            require_confirmation=True,
        )


def test_gui_mock_runner_builds_optimize_and_final_artifacts(tmp_path: Path) -> None:
    store = JobStore(runner_name="mock")
    runner = MockRunner(store, runtime_root=tmp_path / "runtime")
    optimize_spec = WorkflowSpec.from_mapping(
        {
            "workflow": "optimize",
            "lang": "en",
            "data_root": "data",
            "run_dir": "runs",
            "folds": "3",
        },
        workspace=tmp_path,
        require_confirmation=False,
    )
    final_spec = WorkflowSpec.from_mapping(
        {
            "workflow": "final",
            "lang": "en",
            "model": "runs/en-optimize/best-model.joblib",
            "team_name": "demo-team",
            "run_dir": "runs",
        },
        workspace=tmp_path,
        require_confirmation=False,
    )

    optimize_payload = runner._build_payload(optimize_spec, "job-optimize")
    final_payload = runner._build_payload(final_spec, "job-final")

    assert Path(optimize_payload["artifacts"]["selection_report"]).exists()
    assert Path(optimize_payload["artifacts"]["practice_evaluation_report"]).exists()
    assert Path(final_payload["artifacts"]["prediction_report"]).exists()
    assert Path(final_payload["artifacts"]["submission"]).exists()


def _make_state(workspace: Path) -> ServerState:
    store = JobStore(runner_name="mock")
    runtime_root = workspace / "runtime"
    runner = MockRunner(store, runtime_root=runtime_root)
    return ServerState(
        workspace=workspace,
        runner_name="mock",
        store=store,
        runner=runner,
        runtime_root=runtime_root,
    )
