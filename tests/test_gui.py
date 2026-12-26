from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import pytest

from bot_or_not.gui import (
    JobStore,
    MockRunner,
    ServerState,
    WorkflowSpec,
    WorkflowValidationError,
    _html_page,
    _job_payload,
    _make_handler,
)
from bot_or_not.gui_jobs import ArtifactRecord, LiveCliRunner
from bot_or_not.gui_page import render_page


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


def test_gui_public_imports_remain_compatible() -> None:
    from bot_or_not import gui, gui_jobs, gui_workflows

    for name in ("WorkflowSpec", "WorkflowValidationError"):
        assert getattr(gui, name) is getattr(gui_workflows, name)
    for name in ("ArtifactRecord", "JobRecord", "JobStore", "LiveCliRunner", "MockRunner"):
        assert getattr(gui, name) is getattr(gui_jobs, name)


def test_page_renderer_escapes_dynamic_values_in_one_pass() -> None:
    page = render_page(
        workspace=Path('/workspace/<script>"&@@RUNNER_NAME@@'),
        runner_name='<mock & "runner">', train_model_types=('auto', '\"><script>&'),
    )
    assert '/workspace/&lt;script&gt;&quot;&amp;@@RUNNER_NAME@@' in page
    assert '&lt;mock &amp; &quot;runner&quot;&gt;' in page
    assert '<option value="&quot;&gt;&lt;script&gt;&amp;">&quot;&gt;&lt;script&gt;&amp;</option>' in page
    assert 'form.addEventListener("submit", (event) => submitForm(form, event));' in page
    assert "<script>\"" not in page


def test_job_store_live_guard_is_atomic_and_snapshots_are_defensive(tmp_path: Path) -> None:
    store = JobStore(runner_name="live")
    spec = WorkflowSpec("train", "en", ("python", "-m", "bot_or_not.train"), str(tmp_path), "train")
    barrier = threading.Barrier(2)

    def create():
        barrier.wait()
        try:
            return store.create_job(spec)
        except WorkflowValidationError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: create(), range(2)))
    assert sum(job is not None for job in results) == 1
    job = next(job for job in results if job is not None)
    job.status = "succeeded"
    assert store.get_job(job.job_id).status == "queued"
    store.mark_running(job.job_id)
    store.mark_succeeded(
        job.job_id, result={"nested": {"values": [1]}},
        artifacts=[ArtifactRecord("artifact-1", "model", str(tmp_path / "model"))],
    )
    snapshot = store.get_job(job.job_id)
    snapshot.result["nested"]["values"].append(2)
    snapshot.artifacts.clear()
    assert store.get_job(job.job_id).result == {"nested": {"values": [1]}}
    assert len(store.get_job(job.job_id).artifacts) == 1
    assert store.create_job(spec).status == "queued"


@pytest.mark.parametrize("return_code, stdout, status", [
    (0, '{"ok": true}', "succeeded"),
    (1, "", "failed"),
    (0, "not json", "failed"),
])
def test_live_runner_uses_argv_without_shell_and_captures_streams(
    monkeypatch, tmp_path: Path, return_code, stdout, status,
) -> None:
    store = JobStore(runner_name="live")
    command = ("python path", "-m", "bot_or_not.train", "--labels", "a; echo unsafe")
    spec = WorkflowSpec("train", "en", command, str(tmp_path), "train")
    calls = []

    class FakeProcess:
        def __init__(self):
            self.stdout = StringIO(stdout)
            self.stderr = StringIO("status log\n")

        def wait(self):
            return return_code

    def popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return FakeProcess()

    monkeypatch.setattr("bot_or_not.gui_jobs.subprocess.Popen", popen)
    job = store.create_job(spec)
    LiveCliRunner(store)._run_job(spec, job.job_id)
    snapshot = store.get_job(job.job_id)
    assert snapshot.status == status
    expected_logs = "status log\n"
    if status == "failed" and stdout:
        expected_logs += f"\n[stdout]\n{stdout}\n"
    assert snapshot.logs == expected_logs
    assert snapshot.stdout == stdout
    assert calls[0][0] == command
    assert calls[0][1]["cwd"] == str(tmp_path)
    assert "shell" not in calls[0][1]
    if status == "succeeded":
        assert snapshot.result == {"ok": True}
    else:
        assert snapshot.error
    # Completion/failure both release the live-job slot.
    assert store.create_job(spec).status == "queued"


def test_http_adapters_keep_runner_substitution_and_artifact_routes_without_sockets(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    submitted = []
    artifact_path = tmp_path / "model.joblib"
    artifact_path.write_bytes(b"fake model")

    class SubstituteRunner:
        def submit(self, spec, job_id):
            submitted.append(spec)
            state.store.mark_succeeded(
                job_id, result={"model_out": str(artifact_path)},
                artifacts=[ArtifactRecord("artifact-1", "model_out", str(artifact_path))],
            )

    state.runner = SubstituteRunner()
    handler_type = _make_handler(state)

    def request(method, path, payload=None):
        # Exercise the actual route methods without opening a network listener.
        handler = object.__new__(handler_type)
        handler.path = path
        responses = []
        handler._read_payload = lambda: payload
        handler._send_json = lambda status, body: responses.append((int(status), body))
        handler._send_html = lambda body: responses.append((200, body))
        handler._send_file = lambda file: responses.append((200, file.read_bytes()))
        getattr(handler, f"do_{method}")()
        return responses[0]

    payload = {"workflow": "final", "lang": "en", "model": "model.joblib", "team_name": "test", "run_dir": "runs"}
    assert request("GET", "/health") == (200, {"ok": True})
    assert request("GET", "/")[1] == _html_page(state)
    assert request("POST", "/preview", payload)[0] == 200
    assert not submitted
    assert request("POST", "/jobs", payload)[0] == 400
    status, job = request("POST", "/jobs", {**payload, "confirm_expensive": "1"})
    assert status == 202
    assert len(submitted) == 1
    assert submitted[0].workflow == "final"
    assert job["status"] == "succeeded"
    assert job == _job_payload(state.store.get_job(job["job_id"]))
    assert request("GET", f'/jobs/{job["job_id"]}') == (200, job)
    download_url = job["artifacts"][0]["download_url"]
    assert download_url == f'/jobs/{job["job_id"]}/artifacts/artifact-1'
    assert request("GET", download_url) == (200, b"fake model")
    assert request("GET", f'/jobs/{job["job_id"]}/artifacts/missing')[0] == 404
    assert request("GET", "/jobs/missing")[0] == 404
    assert request("GET", "/missing")[0] == 404
