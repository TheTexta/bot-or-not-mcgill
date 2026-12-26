"""Thread-safe job snapshots, artifact discovery, and substitutable runners."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .gui_workflows import WorkflowSpec, WorkflowValidationError
from .io_utils import default_submission_path, write_json_file
from .modeling import SELECTION_RULE_VERSION


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    artifact_id: str
    label: str
    path: str


@dataclass(slots=True)
class JobRecord:
    job_id: str
    workflow: str
    lang: str
    summary: str
    command: str
    status: str = "queued"
    created_at_utc: str = field(default_factory=_utc_now)
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    logs: str = ""
    stdout: str = ""
    error: str | None = None
    result: dict[str, Any] | None = None
    artifacts: list[ArtifactRecord] = field(default_factory=list)


class JobStore:
    def __init__(self, *, runner_name: str) -> None:
        self.runner_name = runner_name
        self._jobs: dict[str, JobRecord] = {}
        self._active_live_job_id: str | None = None
        self._lock = threading.RLock()

    def create_job(self, spec: WorkflowSpec) -> JobRecord:
        with self._lock:
            if self.runner_name == "live" and self._active_live_job_id:
                active_job = self._jobs.get(self._active_live_job_id)
                if active_job and active_job.status in {"queued", "running"}:
                    raise WorkflowValidationError(
                        "Another live job is still running. Wait for it to finish before starting a new one."
                    )
            job_id = uuid.uuid4().hex[:12]
            job = JobRecord(
                job_id=job_id,
                workflow=spec.workflow,
                lang=spec.lang,
                summary=spec.summary,
                command=spec.command_preview,
            )
            self._jobs[job_id] = job
            if self.runner_name == "live":
                self._active_live_job_id = job_id
            return self._clone_job(job)

    def mark_running(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at_utc = _utc_now()

    def append_log(self, job_id: str, text: str) -> None:
        with self._lock:
            self._jobs[job_id].logs += text

    def append_stdout(self, job_id: str, text: str) -> None:
        with self._lock:
            self._jobs[job_id].stdout += text

    def mark_succeeded(
        self,
        job_id: str,
        *,
        result: dict[str, Any],
        artifacts: list[ArtifactRecord],
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "succeeded"
            job.result = result
            job.artifacts = artifacts
            job.finished_at_utc = _utc_now()
            if self._active_live_job_id == job_id:
                self._active_live_job_id = None

    def mark_failed(self, job_id: str, *, error: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "failed"
            job.error = error
            job.finished_at_utc = _utc_now()
            if self._active_live_job_id == job_id:
                self._active_live_job_id = None

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._clone_job(job)

    def _clone_job(self, job: JobRecord) -> JobRecord:
        return JobRecord(
            job_id=job.job_id,
            workflow=job.workflow,
            lang=job.lang,
            summary=job.summary,
            command=job.command,
            status=job.status,
            created_at_utc=job.created_at_utc,
            started_at_utc=job.started_at_utc,
            finished_at_utc=job.finished_at_utc,
            logs=job.logs,
            stdout=job.stdout,
            error=job.error,
            result=json.loads(json.dumps(job.result)) if job.result is not None else None,
            artifacts=list(job.artifacts),
        )


def _stream_reader(
    store: JobStore,
    job_id: str,
    stream: Any,
    *,
    sink: str,
) -> None:
    try:
        while True:
            chunk = stream.readline()
            if chunk == "":
                break
            if sink == "logs":
                store.append_log(job_id, chunk)
            else:
                store.append_stdout(job_id, chunk)
    finally:
        stream.close()


def _extract_artifacts(payload: dict[str, Any]) -> list[ArtifactRecord]:
    collected: list[tuple[str, Path]] = []

    def visit(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                visit(nested, path + (str(key),))
            return
        if not isinstance(value, str):
            return
        candidate = Path(value)
        if not candidate.is_file():
            return
        if path == ("model_out",):
            collected.append(("model_out", candidate))
            return
        if "artifacts" not in path:
            return
        artifact_index = path.index("artifacts")
        label_parts = [part for part in path[:artifact_index] + path[artifact_index + 1 :] if part]
        label = ".".join(label_parts) or candidate.name
        collected.append((label, candidate))

    visit(payload, ())
    artifacts: list[ArtifactRecord] = []
    seen_paths: set[Path] = set()
    for index, (label, path) in enumerate(collected, start=1):
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        artifacts.append(
            ArtifactRecord(
                artifact_id=f"artifact-{index}",
                label=label,
                path=str(resolved),
            )
        )
    return artifacts


class LiveCliRunner:
    def __init__(self, store: JobStore) -> None:
        self.store = store

    def submit(self, spec: WorkflowSpec, job_id: str) -> None:
        thread = threading.Thread(target=self._run_job, args=(spec, job_id), daemon=True)
        thread.start()

    def _run_job(self, spec: WorkflowSpec, job_id: str) -> None:
        self.store.mark_running(job_id)
        stdout_text = ""
        try:
            env = dict(os.environ)
            env.setdefault("BOT_OR_NOT_VERBOSE", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            process = subprocess.Popen(
                spec.command,
                cwd=spec.cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            assert process.stderr is not None
            stderr_thread = threading.Thread(
                target=_stream_reader,
                args=(self.store, job_id, process.stderr),
                kwargs={"sink": "logs"},
                daemon=True,
            )
            stdout_thread = threading.Thread(
                target=_stream_reader,
                args=(self.store, job_id, process.stdout),
                kwargs={"sink": "stdout"},
                daemon=True,
            )
            stderr_thread.start()
            stdout_thread.start()
            return_code = process.wait()
            stderr_thread.join()
            stdout_thread.join()
            job = self.store.get_job(job_id)
            stdout_text = job.stdout if job is not None else ""
            if return_code != 0:
                raise RuntimeError(
                    f"Command exited with status {return_code}. Review stderr for details."
                )
            try:
                payload = json.loads(stdout_text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "The workflow finished but stdout was not valid JSON."
                ) from exc
            self.store.mark_succeeded(
                job_id,
                result=payload,
                artifacts=_extract_artifacts(payload),
            )
        except Exception as exc:
            if stdout_text:
                self.store.append_log(job_id, f"\n[stdout]\n{stdout_text}\n")
            self.store.mark_failed(job_id, error=str(exc))


class MockRunner:
    def __init__(self, store: JobStore, *, runtime_root: Path) -> None:
        self.store = store
        self.runtime_root = runtime_root

    def submit(self, spec: WorkflowSpec, job_id: str) -> None:
        thread = threading.Thread(target=self._run_job, args=(spec, job_id), daemon=True)
        thread.start()

    def _run_job(self, spec: WorkflowSpec, job_id: str) -> None:
        self.store.mark_running(job_id)
        self.store.append_log(job_id, f"[mock] accepted {spec.workflow} request\n")
        time.sleep(0.05)
        self.store.append_log(job_id, "[mock] no real training or scoring was executed\n")
        payload = self._build_payload(spec, job_id)
        self.store.mark_succeeded(
            job_id,
            result=payload,
            artifacts=_extract_artifacts(payload),
        )

    def _build_payload(self, spec: WorkflowSpec, job_id: str) -> dict[str, Any]:
        job_root = self.runtime_root / job_id
        job_root.mkdir(parents=True, exist_ok=True)
        if spec.workflow == "train":
            return self._build_train_payload(spec, job_root)
        if spec.workflow == "optimize":
            return self._build_optimize_payload(spec, job_root)
        if spec.workflow == "practice":
            return self._build_practice_payload(spec, job_root)
        return self._build_final_payload(spec, job_root)

    def _build_train_payload(self, spec: WorkflowSpec, job_root: Path) -> dict[str, Any]:
        model_path = job_root / f"{spec.lang}-mock-model.joblib"
        model_path.write_text("mock model bundle\n", encoding="utf-8")
        return {
            "model_out": str(model_path),
            "training_dataset_ids": [30],
            "lang": spec.lang,
            "selected_model_type": "histgb",
            "threshold": 0.61,
            "metric_summary": {
                "selected_model_type": "histgb",
                "selected_cv": {
                    "model_type": "histgb",
                    "feature_version": "v3",
                    "folds": 5,
                    "threshold": 0.61,
                    "overall": {"utility": 18, "fp": 1},
                    "per_fold": [],
                },
                "selected_holdout": {
                    "holdout_account_count": 4,
                    "utility": 6,
                    "fp": 0,
                },
                "auxiliary_sources": [],
            },
            "candidate_summaries": {
                "histgb": {
                    "model_type": "histgb",
                    "feature_version": "v3",
                    "folds": 5,
                    "threshold": 0.61,
                    "overall": {"utility": 18, "fp": 1},
                    "per_fold": [],
                }
            },
            "selection_rule_version": SELECTION_RULE_VERSION,
            "auxiliary_sources": [],
        }

    def _build_practice_payload(self, spec: WorkflowSpec, job_root: Path) -> dict[str, Any]:
        if spec.lang == "both":
            summary_path = job_root / "summary.json"
            en_payload = self._build_language_run(job_root / "en", "en", team_name="mock-team", mode="practice")
            fr_payload = self._build_language_run(job_root / "fr", "fr", team_name="mock-team", mode="practice")
            payload = {
                "run_dir": str(job_root),
                "mode": "practice",
                "lang": "both",
                "languages": {"en": en_payload, "fr": fr_payload},
                "artifacts": {
                    "summary": str(summary_path),
                    "en_dir": str(job_root / "en"),
                    "fr_dir": str(job_root / "fr"),
                },
            }
            write_json_file(payload, summary_path)
            return payload
        language_payload = self._build_language_run(
            job_root,
            spec.lang,
            team_name="mock-team",
            mode="practice",
        )
        return {"run_dir": str(job_root), **language_payload}

    def _build_optimize_payload(self, spec: WorkflowSpec, job_root: Path) -> dict[str, Any]:
        if spec.lang == "both":
            summary_path = job_root / "summary.json"
            en_payload = self._build_optimize_language_run(job_root / "en", "en")
            fr_payload = self._build_optimize_language_run(job_root / "fr", "fr")
            payload = {
                "run_dir": str(job_root),
                "mode": "optimize",
                "lang": "both",
                "languages": {"en": en_payload, "fr": fr_payload},
                "artifacts": {
                    "summary": str(summary_path),
                    "en_dir": str(job_root / "en"),
                    "fr_dir": str(job_root / "fr"),
                },
            }
            write_json_file(payload, summary_path)
            return payload
        language_payload = self._build_optimize_language_run(job_root, spec.lang)
        return {"run_dir": str(job_root), **language_payload}

    def _build_final_payload(self, spec: WorkflowSpec, job_root: Path) -> dict[str, Any]:
        if spec.lang == "both":
            summary_path = job_root / "summary.json"
            en_payload = self._build_language_run(job_root / "en", "en", team_name="mock-team-final", mode="final")
            fr_payload = self._build_language_run(job_root / "fr", "fr", team_name="mock-team-final", mode="final")
            payload = {
                "run_dir": str(job_root),
                "mode": "final",
                "lang": "both",
                "languages": {"en": en_payload, "fr": fr_payload},
                "artifacts": {
                    "summary": str(summary_path),
                    "en_dir": str(job_root / "en"),
                    "fr_dir": str(job_root / "fr"),
                },
            }
            write_json_file(payload, summary_path)
            return payload
        language_payload = self._build_language_run(
            job_root,
            spec.lang,
            team_name="mock-team-final",
            mode="final",
        )
        return {"run_dir": str(job_root), **language_payload}

    def _build_language_run(
        self,
        run_dir: Path,
        lang: str,
        *,
        team_name: str,
        mode: str,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "best-model.joblib"
        selection_report_path = run_dir / "selection-report.json"
        model_path.write_text("mock model bundle\n", encoding="utf-8")
        write_json_file({"lang": lang, "mode": mode}, selection_report_path)
        submission_path = run_dir / default_submission_path(team_name, lang)
        submission_path.write_text("user-1\nuser-7\n", encoding="utf-8")

        if mode == "practice":
            evaluation_report_path = run_dir / "evaluation-report.json"
            write_json_file({"lang": lang, "mode": mode}, evaluation_report_path)
            return {
                "dataset_id": 30 if lang == "en" else 31,
                "lang": lang,
                "dataset_json": f"/mock/{lang}/dataset.posts&users.json",
                "labels_path": f"/mock/{lang}/dataset.bots.txt",
                "selected_model_type": "histgb",
                "threshold": 0.61,
                "training_dataset_ids": [30 if lang == "en" else 31],
                "auxiliary_sources": [],
                "metric_summary": {"selected_holdout": {"holdout_account_count": 4}},
                "candidate_summaries": {},
                "artifacts": {
                    "best_model": str(model_path),
                    "selection_report": str(selection_report_path),
                    "evaluation_report": str(evaluation_report_path),
                    "submission": str(submission_path),
                },
            }

        prediction_report_path = run_dir / "prediction-report.json"
        write_json_file({"lang": lang, "mode": mode}, prediction_report_path)
        return {
            "dataset_id": 30 if lang == "en" else 31,
            "lang": lang,
            "dataset_json": f"/mock/{lang}/dataset.posts&users.json",
            "source_model": f"/mock/{lang}/best-model.joblib",
            "selected_model_type": "histgb",
            "threshold": 0.61,
            "training_dataset_ids": [30 if lang == "en" else 31],
            "auxiliary_sources": [],
            "predicted_positive_count": 2,
            "artifacts": {
                "best_model": str(model_path),
                "selection_report": str(selection_report_path),
                "prediction_report": str(prediction_report_path),
                "submission": str(submission_path),
            },
        }

    def _build_optimize_language_run(
        self,
        run_dir: Path,
        lang: str,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "best-model.joblib"
        selection_report_path = run_dir / "selection-report.json"
        practice_report_path = run_dir / "practice-evaluation-report.json"
        model_path.write_text("mock model bundle\n", encoding="utf-8")
        write_json_file({"lang": lang, "mode": "optimize"}, selection_report_path)
        write_json_file({"lang": lang, "mode": "optimize"}, practice_report_path)

        official_dataset_ids = [1, 3, 5] if lang == "en" else [2, 4, 6]
        practice_dataset_id = 30 if lang == "en" else 31
        return {
            "lang": lang,
            "mode": "optimize",
            "official_dataset_ids": official_dataset_ids,
            "practice_dataset_id": practice_dataset_id,
            "selected_model_type": "ensemble",
            "threshold": 0.56,
            "training_dataset_ids": official_dataset_ids,
            "selected_trial": {
                "trial_name": "official_only",
                "selected_model_type": "ensemble",
                "threshold": 0.56,
                "training_dataset_ids": official_dataset_ids,
                "official_validation": {"utility": 24, "fp": 1},
                "practice_evaluation": {"utility": 12, "fp": 0},
                "auxiliary_sources": [],
                "auxiliary_policy": {"common_features_only": False, "weight": 1.0},
                "auxiliary_weight": 1.0,
                "auxiliary_common_features_only": False,
            },
            "practice_evaluation": {
                "dataset_id": practice_dataset_id,
                "dataset_lang": lang,
                "evaluation_scope": "labeled_dataset",
                "selected_model_type": "ensemble",
                "utility": 12,
                "fp": 0,
            },
            "artifacts": {
                "best_model": str(model_path),
                "selection_report": str(selection_report_path),
                "practice_evaluation_report": str(practice_report_path),
            },
        }
