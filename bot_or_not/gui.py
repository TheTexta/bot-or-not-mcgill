from __future__ import annotations

import argparse
import html
import json
import mimetypes
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .io_utils import default_submission_path, write_json_file
from .modeling import SELECTION_RULE_VERSION, TRAIN_MODEL_TYPES


class WorkflowValidationError(ValueError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_path(raw_value: str, workspace: Path) -> str:
    path = Path(raw_value.strip()).expanduser()
    if not path.is_absolute():
        path = (workspace / path).resolve()
    return str(path)


def _require_field(mapping: dict[str, str], name: str) -> str:
    value = mapping.get(name, "").strip()
    if not value:
        raise WorkflowValidationError(f"'{name}' is required.")
    return value


def _optional_field(mapping: dict[str, str], name: str) -> str | None:
    value = mapping.get(name, "").strip()
    return value or None


def _parse_int(mapping: dict[str, str], name: str, *, default: int) -> int:
    raw_value = mapping.get(name, "").strip()
    if not raw_value:
        value = default
    else:
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise WorkflowValidationError(f"'{name}' must be an integer.") from exc
    if value <= 0:
        raise WorkflowValidationError(f"'{name}' must be greater than zero.")
    return value


def _parse_aux_weight(mapping: dict[str, str]) -> float:
    raw_value = mapping.get("aux_weight", "").strip()
    if not raw_value:
        return 1.0
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise WorkflowValidationError("'aux_weight' must be a float.") from exc
    if value <= 0.0 or value > 1.0:
        raise WorkflowValidationError("'aux_weight' must satisfy 0 < aux_weight <= 1.")
    return value


def _parse_checkbox(mapping: dict[str, str], name: str) -> bool:
    return mapping.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _validate_train_model_type(model_type: str) -> str:
    if model_type not in TRAIN_MODEL_TYPES:
        raise WorkflowValidationError(
            f"'model_type' must be one of {', '.join(TRAIN_MODEL_TYPES)}."
        )
    return model_type


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    workflow: str
    lang: str
    command: tuple[str, ...]
    cwd: str
    summary: str

    @property
    def command_preview(self) -> str:
        return shlex.join(self.command)

    @classmethod
    def from_mapping(
        cls,
        mapping: dict[str, str],
        *,
        workspace: Path,
        require_confirmation: bool,
    ) -> "WorkflowSpec":
        workflow = _require_field(mapping, "workflow")
        if require_confirmation and not _parse_checkbox(mapping, "confirm_expensive"):
            raise WorkflowValidationError("Confirm the expensive local run before submitting.")
        if workflow == "train":
            return cls._build_train(mapping, workspace)
        if workflow == "optimize":
            return cls._build_optimize(mapping, workspace)
        if workflow == "practice":
            return cls._build_practice(mapping, workspace)
        if workflow == "final":
            return cls._build_final(mapping, workspace)
        raise WorkflowValidationError(
            "Unsupported workflow. Expected 'train', 'optimize', 'practice', or 'final'."
        )

    @classmethod
    def _build_train(cls, mapping: dict[str, str], workspace: Path) -> "WorkflowSpec":
        lang = _require_field(mapping, "lang")
        if lang not in {"en", "fr"}:
            raise WorkflowValidationError("Train supports only 'en' or 'fr'.")
        dataset_json = _normalize_path(_require_field(mapping, "dataset_json"), workspace)
        labels = _normalize_path(_require_field(mapping, "labels"), workspace)
        model_out = _normalize_path(_require_field(mapping, "model_out"), workspace)
        model_type = _validate_train_model_type(mapping.get("model_type", "auto").strip() or "auto")
        folds = _parse_int(mapping, "folds", default=5)
        aux_manifest = _optional_field(mapping, "aux_manifest")
        aux_weight = _parse_aux_weight(mapping)
        aux_common_features_only = _parse_checkbox(mapping, "aux_common_features_only")
        if (aux_weight != 1.0 or aux_common_features_only) and not aux_manifest:
            raise WorkflowValidationError(
                "'aux_manifest' is required when auxiliary policy flags are set."
            )

        command = [
            sys.executable,
            "-m",
            "bot_or_not.train",
            "--dataset-json",
            dataset_json,
            "--labels",
            labels,
            "--lang",
            lang,
            "--model-out",
            model_out,
            "--model-type",
            model_type,
            "--folds",
            str(folds),
        ]
        if aux_manifest:
            command.extend(["--aux-manifest", _normalize_path(aux_manifest, workspace)])
            if aux_weight != 1.0:
                command.extend(["--aux-weight", str(aux_weight)])
            if aux_common_features_only:
                command.append("--aux-common-features-only")

        return cls(
            workflow="train",
            lang=lang,
            command=tuple(command),
            cwd=str(workspace),
            summary=f"Train {lang.upper()} model -> {model_out}",
        )

    @classmethod
    def _build_practice(cls, mapping: dict[str, str], workspace: Path) -> "WorkflowSpec":
        lang = _require_field(mapping, "lang")
        if lang not in {"en", "fr", "both"}:
            raise WorkflowValidationError("Practice supports 'en', 'fr', or 'both'.")
        run_dir = _normalize_path(_require_field(mapping, "run_dir"), workspace)
        team_name = _optional_field(mapping, "team_name")
        folds = _parse_int(mapping, "folds", default=5)
        aux_manifest = _optional_field(mapping, "aux_manifest")
        aux_weight = _parse_aux_weight(mapping)
        aux_common_features_only = _parse_checkbox(mapping, "aux_common_features_only")

        command = [
            sys.executable,
            "-m",
            "bot_or_not.compete",
            "practice",
            "--lang",
            lang,
            "--run-dir",
            run_dir,
            "--folds",
            str(folds),
        ]
        if team_name:
            command.extend(["--team-name", team_name])

        if lang == "both":
            if aux_manifest or aux_weight != 1.0 or aux_common_features_only:
                raise WorkflowValidationError(
                    "Bilingual practice does not support auxiliary manifests or auxiliary policy flags."
                )
            command.extend(
                [
                    "--dataset-json-en",
                    _normalize_path(_require_field(mapping, "dataset_json_en"), workspace),
                    "--labels-en",
                    _normalize_path(_require_field(mapping, "labels_en"), workspace),
                    "--dataset-json-fr",
                    _normalize_path(_require_field(mapping, "dataset_json_fr"), workspace),
                    "--labels-fr",
                    _normalize_path(_require_field(mapping, "labels_fr"), workspace),
                ]
            )
        else:
            command.extend(
                [
                    "--dataset-json",
                    _normalize_path(_require_field(mapping, "dataset_json"), workspace),
                    "--labels",
                    _normalize_path(_require_field(mapping, "labels"), workspace),
                ]
            )
            if (aux_weight != 1.0 or aux_common_features_only) and not aux_manifest:
                raise WorkflowValidationError(
                    "'aux_manifest' is required when auxiliary policy flags are set."
                )
            if aux_manifest:
                command.extend(["--aux-manifest", _normalize_path(aux_manifest, workspace)])
                if aux_weight != 1.0:
                    command.extend(["--aux-weight", str(aux_weight)])
                if aux_common_features_only:
                    command.append("--aux-common-features-only")

        label = "bilingual" if lang == "both" else lang.upper()
        return cls(
            workflow="practice",
            lang=lang,
            command=tuple(command),
            cwd=str(workspace),
            summary=f"Practice run ({label}) -> {run_dir}",
        )

    @classmethod
    def _build_optimize(cls, mapping: dict[str, str], workspace: Path) -> "WorkflowSpec":
        lang = _require_field(mapping, "lang")
        if lang not in {"en", "fr", "both"}:
            raise WorkflowValidationError("Optimize supports 'en', 'fr', or 'both'.")
        data_root = _normalize_path(mapping.get("data_root", "").strip() or "data", workspace)
        run_dir = _normalize_path(_require_field(mapping, "run_dir"), workspace)
        folds = _parse_int(mapping, "folds", default=3)
        pan_sweep = _parse_checkbox(mapping, "pan_sweep")
        pan_manifest = _optional_field(mapping, "pan_manifest")
        if pan_manifest and not pan_sweep:
            raise WorkflowValidationError("'pan_manifest' requires PAN sweep to be enabled.")
        if lang == "fr" and pan_sweep:
            raise WorkflowValidationError("French optimize runs do not support PAN sweep.")

        command = [
            sys.executable,
            "-m",
            "bot_or_not.compete",
            "optimize",
            "--lang",
            lang,
            "--data-root",
            data_root,
            "--run-dir",
            run_dir,
            "--folds",
            str(folds),
        ]
        if pan_sweep:
            command.append("--pan-sweep")
        if pan_manifest:
            command.extend(["--pan-manifest", _normalize_path(pan_manifest, workspace)])

        label = "bilingual" if lang == "both" else lang.upper()
        return cls(
            workflow="optimize",
            lang=lang,
            command=tuple(command),
            cwd=str(workspace),
            summary=f"Optimize official-first ({label}) -> {run_dir}",
        )

    @classmethod
    def _build_final(cls, mapping: dict[str, str], workspace: Path) -> "WorkflowSpec":
        lang = _require_field(mapping, "lang")
        if lang not in {"en", "fr", "both"}:
            raise WorkflowValidationError("Final supports 'en', 'fr', or 'both'.")
        run_dir = _normalize_path(_require_field(mapping, "run_dir"), workspace)
        team_name = _require_field(mapping, "team_name")
        command = [
            sys.executable,
            "-m",
            "bot_or_not.compete",
            "final",
            "--lang",
            lang,
            "--run-dir",
            run_dir,
            "--team-name",
            team_name,
        ]

        if lang == "both":
            dataset_json_en = _optional_field(mapping, "dataset_json_en")
            dataset_json_fr = _optional_field(mapping, "dataset_json_fr")
            if dataset_json_en:
                command.extend(["--dataset-json-en", _normalize_path(dataset_json_en, workspace)])
            command.extend(["--model-en", _normalize_path(_require_field(mapping, "model_en"), workspace)])
            if dataset_json_fr:
                command.extend(["--dataset-json-fr", _normalize_path(dataset_json_fr, workspace)])
            command.extend(["--model-fr", _normalize_path(_require_field(mapping, "model_fr"), workspace)])
        else:
            dataset_json = _optional_field(mapping, "dataset_json")
            if dataset_json:
                command.extend(["--dataset-json", _normalize_path(dataset_json, workspace)])
            command.extend(["--model", _normalize_path(_require_field(mapping, "model"), workspace)])

        label = "bilingual" if lang == "both" else lang.upper()
        return cls(
            workflow="final",
            lang=lang,
            command=tuple(command),
            cwd=str(workspace),
            summary=f"Final scoring ({label}) -> {run_dir}",
        )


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


@dataclass(slots=True)
class ServerState:
    workspace: Path
    runner_name: str
    store: JobStore
    runner: LiveCliRunner | MockRunner
    runtime_root: Path


def _job_payload(job: JobRecord) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "workflow": job.workflow,
        "lang": job.lang,
        "summary": job.summary,
        "command": job.command,
        "status": job.status,
        "created_at_utc": job.created_at_utc,
        "started_at_utc": job.started_at_utc,
        "finished_at_utc": job.finished_at_utc,
        "logs": job.logs,
        "stdout": job.stdout,
        "error": job.error,
        "result": job.result,
        "artifacts": [
            {
                "artifact_id": artifact.artifact_id,
                "label": artifact.label,
                "path": artifact.path,
                "download_url": f"/jobs/{job.job_id}/artifacts/{artifact.artifact_id}",
            }
            for artifact in job.artifacts
        ],
    }


def _html_page(state: ServerState) -> str:
    workspace = html.escape(str(state.workspace))
    runner_name = html.escape(state.runner_name)
    train_model_options = "\n".join(
        f'<option value="{html.escape(model_type)}">{html.escape(model_type)}</option>'
        for model_type in TRAIN_MODEL_TYPES
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>bot-or-not localhost GUI</title>
  <style>
    :root {{
      --bg: #f4efe3;
      --panel: rgba(255, 252, 245, 0.92);
      --ink: #18222d;
      --muted: #5b6773;
      --line: #cdbfa8;
      --accent: #0e6b5c;
      --accent-strong: #0a4f45;
      --warn: #b14b28;
      --shadow: 0 18px 40px rgba(24, 34, 45, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(14, 107, 92, 0.18), transparent 28%),
        radial-gradient(circle at top right, rgba(177, 75, 40, 0.15), transparent 30%),
        linear-gradient(180deg, #faf5ea 0%, #efe5d1 100%);
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, Georgia, serif;
    }}
    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 20px 56px;
    }}
    header {{
      margin-bottom: 24px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: clamp(2rem, 4vw, 3.4rem);
      line-height: 0.95;
      letter-spacing: -0.04em;
    }}
    .lede {{
      margin: 0;
      max-width: 56rem;
      color: var(--muted);
      font-size: 1.05rem;
    }}
    .meta {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 14px;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 0.9rem;
    }}
    .pill {{
      padding: 8px 12px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.6);
    }}
    .warning {{
      margin: 24px 0;
      padding: 16px 18px;
      border-left: 4px solid var(--warn);
      background: rgba(177, 75, 40, 0.1);
      color: #5d2314;
      box-shadow: var(--shadow);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px;
    }}
    section {{
      padding: 18px;
      border: 1px solid rgba(24, 34, 45, 0.12);
      border-radius: 20px;
      background: var(--panel);
      box-shadow: var(--shadow);
      backdrop-filter: blur(8px);
    }}
    h2 {{
      margin: 0 0 4px;
      font-size: 1.35rem;
    }}
    .section-copy {{
      margin: 0 0 18px;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    form {{
      display: grid;
      gap: 14px;
    }}
    .group {{
      display: grid;
      gap: 10px;
    }}
    .split {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    label {{
      display: grid;
      gap: 6px;
      font-size: 0.92rem;
    }}
    input, select, button, textarea {{
      font: inherit;
    }}
    input, select {{
      width: 100%;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.85);
      color: var(--ink);
    }}
    .checkbox {{
      display: flex;
      align-items: flex-start;
      gap: 8px;
      line-height: 1.35;
    }}
    .checkbox input {{
      width: auto;
      margin-top: 3px;
    }}
    .subtle {{
      color: var(--muted);
      font-size: 0.82rem;
    }}
    .actions {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }}
    button {{
      appearance: none;
      border: 0;
      border-radius: 999px;
      padding: 11px 16px;
      cursor: pointer;
      background: var(--accent);
      color: white;
      font-weight: 600;
      transition: transform 120ms ease, background 120ms ease;
    }}
    button:hover {{
      transform: translateY(-1px);
      background: var(--accent-strong);
    }}
    button.preview {{
      background: rgba(24, 34, 45, 0.12);
      color: var(--ink);
    }}
    pre, code {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    }}
    .output {{
      display: grid;
      gap: 10px;
      margin-top: 8px;
    }}
    .box {{
      padding: 12px;
      border-radius: 14px;
      background: rgba(17, 25, 34, 0.94);
      color: #f7f2ea;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
      min-height: 48px;
      max-height: 220px;
    }}
    .status {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 0.88rem;
      color: var(--muted);
    }}
    .status strong {{
      color: var(--ink);
    }}
    .artifacts {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .artifacts a {{
      text-decoration: none;
      color: var(--accent-strong);
      background: rgba(14, 107, 92, 0.08);
      border: 1px solid rgba(14, 107, 92, 0.2);
      border-radius: 999px;
      padding: 7px 11px;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 0.82rem;
    }}
    .hidden {{ display: none; }}
    @media (max-width: 820px) {{
      .split {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>bot-or-not localhost GUI</h1>
      <p class="lede">Thin local control panel for training, official-first optimize runs, and competition scoring. It wraps the existing CLI, keeps status in memory, and requires explicit confirmation before any expensive live execution.</p>
      <div class="meta">
        <span class="pill">workspace: {workspace}</span>
        <span class="pill">runner: {runner_name}</span>
      </div>
    </header>

    <div class="warning">
      Live submissions execute real local training or scoring work. Preview the exact command first, then tick the confirmation box only when you want to spend compute.
    </div>

    <div class="grid">
      <section>
        <h2>Train</h2>
        <p class="section-copy">Fit a single-language model bundle. Auxiliary options are available here.</p>
        <form data-workflow="train">
          <input type="hidden" name="workflow" value="train">
          <div class="split">
            <label>Language
              <select name="lang">
                <option value="en">en</option>
                <option value="fr">fr</option>
              </select>
            </label>
            <label>Model Type
              <select name="model_type">
                {train_model_options}
              </select>
            </label>
          </div>
          <div class="split">
            <label>Dataset JSON
              <input name="dataset_json" placeholder="data/practice/english/dataset.posts&users.30.json">
            </label>
            <label>Labels
              <input name="labels" placeholder="data/practice/english/dataset.bots.30.txt">
            </label>
          </div>
          <div class="split">
            <label>Model Output
              <input name="model_out" placeholder="models/english-best.joblib">
            </label>
            <label>Folds
              <input name="folds" type="number" min="1" value="5">
            </label>
          </div>
          <div class="split">
            <label>Aux Manifest
              <input name="aux_manifest" placeholder="data/self_collected/english/aux-manifest.pan19-en.json">
            </label>
            <label>Aux Weight
              <input name="aux_weight" type="number" min="0.01" max="1" step="0.01" value="1.0">
            </label>
          </div>
          <label class="checkbox">
            <input type="checkbox" name="aux_common_features_only" value="1">
            <span>Common features only <span class="subtle">Disables profile and timing dense features for mixed-source training.</span></span>
          </label>
          <label class="checkbox">
            <input type="checkbox" name="confirm_expensive" value="1">
            <span>Confirm this expensive local run.</span>
          </label>
          <div class="actions">
            <button type="button" class="preview">Preview Command</button>
            <button type="submit">Start Train Job</button>
          </div>
          <div class="output">
            <div class="status"><strong>Status:</strong> idle</div>
            <pre class="box command-box"></pre>
            <pre class="box logs-box"></pre>
            <pre class="box result-box"></pre>
            <div class="artifacts"></div>
          </div>
        </form>
      </section>

      <section>
        <h2>Practice</h2>
        <p class="section-copy">Create a competition-style practice run directory. Auxiliary options are hidden for bilingual mode.</p>
        <form data-workflow="practice">
          <input type="hidden" name="workflow" value="practice">
          <div class="split">
            <label>Language
              <select name="lang" data-lang-toggle>
                <option value="en">en</option>
                <option value="fr">fr</option>
                <option value="both">both</option>
              </select>
            </label>
            <label>Folds
              <input name="folds" type="number" min="1" value="5">
            </label>
          </div>
          <div class="split single-lang-fields">
            <label>Dataset JSON
              <input name="dataset_json" placeholder="data/practice/english/dataset.posts&users.30.json">
            </label>
            <label>Labels
              <input name="labels" placeholder="data/practice/english/dataset.bots.30.txt">
            </label>
          </div>
          <div class="group both-lang-fields hidden">
            <div class="split">
              <label>Dataset JSON EN
                <input name="dataset_json_en" placeholder="data/practice/english/dataset.posts&users.30.json">
              </label>
              <label>Labels EN
                <input name="labels_en" placeholder="data/practice/english/dataset.bots.30.txt">
              </label>
            </div>
            <div class="split">
              <label>Dataset JSON FR
                <input name="dataset_json_fr" placeholder="data/practice/french/dataset.posts&users.31.json">
              </label>
              <label>Labels FR
                <input name="labels_fr" placeholder="data/practice/french/dataset.bots.31.txt">
              </label>
            </div>
          </div>
          <div class="split">
            <label>Run Directory
              <input name="run_dir" value="runs">
            </label>
            <label>Team Name
              <input name="team_name" placeholder="optional">
            </label>
          </div>
          <div class="group aux-fields">
            <div class="split">
              <label>Aux Manifest
                <input name="aux_manifest" placeholder="optional auxiliary manifest">
              </label>
              <label>Aux Weight
                <input name="aux_weight" type="number" min="0.01" max="1" step="0.01" value="1.0">
              </label>
            </div>
            <label class="checkbox">
              <input type="checkbox" name="aux_common_features_only" value="1">
              <span>Common features only</span>
            </label>
          </div>
          <label class="checkbox">
            <input type="checkbox" name="confirm_expensive" value="1">
            <span>Confirm this expensive local run.</span>
          </label>
          <div class="actions">
            <button type="button" class="preview">Preview Command</button>
            <button type="submit">Start Practice Job</button>
          </div>
          <div class="output">
            <div class="status"><strong>Status:</strong> idle</div>
            <pre class="box command-box"></pre>
            <pre class="box logs-box"></pre>
            <pre class="box result-box"></pre>
            <div class="artifacts"></div>
          </div>
        </form>
      </section>

      <section>
        <h2>Optimize</h2>
        <p class="section-copy">Recommended competition path. Train official-first models from `data/official/...` and score the labeled practice datasets as external evaluation.</p>
        <form data-workflow="optimize">
          <input type="hidden" name="workflow" value="optimize">
          <div class="split">
            <label>Language
              <select name="lang">
                <option value="en">en</option>
                <option value="fr">fr</option>
                <option value="both">both</option>
              </select>
            </label>
            <label>Folds
              <input name="folds" type="number" min="1" value="3">
            </label>
          </div>
          <div class="split">
            <label>Data Root
              <input name="data_root" value="data">
            </label>
            <label>Run Directory
              <input name="run_dir" value="runs">
            </label>
          </div>
          <div class="split">
            <label>PAN Manifest
              <input name="pan_manifest" placeholder="optional English-only override">
            </label>
            <label class="checkbox">
              <input type="checkbox" name="pan_sweep" value="1">
              <span>Enable English PAN sweep <span class="subtle">Ignored unless running English or bilingual optimize.</span></span>
            </label>
          </div>
          <label class="checkbox">
            <input type="checkbox" name="confirm_expensive" value="1">
            <span>Confirm this expensive local run.</span>
          </label>
          <div class="actions">
            <button type="button" class="preview">Preview Command</button>
            <button type="submit">Start Optimize Job</button>
          </div>
          <div class="output">
            <div class="status"><strong>Status:</strong> idle</div>
            <pre class="box command-box"></pre>
            <pre class="box logs-box"></pre>
            <pre class="box result-box"></pre>
            <div class="artifacts"></div>
          </div>
        </form>
      </section>

      <section>
        <h2>Final</h2>
        <p class="section-copy">Score unlabeled competition data with existing model bundles. Leave dataset fields blank to auto-discover root final datasets like `dataset.posts&users.7.json` and `dataset.posts&users.8.json`.</p>
        <form data-workflow="final">
          <input type="hidden" name="workflow" value="final">
          <div class="split">
            <label>Language
              <select name="lang" data-lang-toggle>
                <option value="en">en</option>
                <option value="fr">fr</option>
                <option value="both">both</option>
              </select>
            </label>
            <label>Team Name
              <input name="team_name" placeholder="required">
            </label>
          </div>
          <div class="split single-lang-fields">
            <label>Dataset JSON
              <input name="dataset_json" placeholder="optional: dataset.posts&users.7.json">
            </label>
            <label>Model
              <input name="model" placeholder="runs/<optimize-run>/best-model.joblib">
            </label>
          </div>
          <div class="group both-lang-fields hidden">
            <div class="split">
              <label>Dataset JSON EN
                <input name="dataset_json_en" placeholder="optional: dataset.posts&users.7.json">
              </label>
              <label>Model EN
                <input name="model_en" placeholder="runs/<en-optimize-run>/best-model.joblib">
              </label>
            </div>
            <div class="split">
              <label>Dataset JSON FR
                <input name="dataset_json_fr" placeholder="optional: dataset.posts&users.8.json">
              </label>
              <label>Model FR
                <input name="model_fr" placeholder="runs/<fr-optimize-run>/best-model.joblib">
              </label>
            </div>
          </div>
          <label>Run Directory
            <input name="run_dir" value="runs">
          </label>
          <label class="checkbox">
            <input type="checkbox" name="confirm_expensive" value="1">
            <span>Confirm this expensive local run.</span>
          </label>
          <div class="actions">
            <button type="button" class="preview">Preview Command</button>
            <button type="submit">Start Final Job</button>
          </div>
          <div class="output">
            <div class="status"><strong>Status:</strong> idle</div>
            <pre class="box command-box"></pre>
            <pre class="box logs-box"></pre>
            <pre class="box result-box"></pre>
            <div class="artifacts"></div>
          </div>
        </form>
      </section>
    </div>
  </main>
  <script>
    const pollTimers = new Map();

    function serializeForm(form) {{
      return new URLSearchParams(new FormData(form));
    }}

    function setHiddenState(form) {{
      const langSelect = form.querySelector("[data-lang-toggle]");
      if (!langSelect) {{
        return;
      }}
      const isBoth = langSelect.value === "both";
      const single = form.querySelector(".single-lang-fields");
      const both = form.querySelector(".both-lang-fields");
      const aux = form.querySelector(".aux-fields");
      if (single) {{
        single.classList.toggle("hidden", isBoth);
      }}
      if (both) {{
        both.classList.toggle("hidden", !isBoth);
      }}
      if (aux) {{
        aux.classList.toggle("hidden", isBoth);
      }}
    }}

    async function requestJson(url, options) {{
      const response = await fetch(url, options);
      const payload = await response.json();
      if (!response.ok) {{
        throw new Error(payload.error || "Request failed");
      }}
      return payload;
    }}

    function renderJob(form, job) {{
      form.querySelector(".status").innerHTML = "<strong>Status:</strong> " + job.status;
      form.querySelector(".command-box").textContent = job.command || "";
      form.querySelector(".logs-box").textContent = job.logs || "";
      const resultBox = form.querySelector(".result-box");
      const resultPayload = {{
        error: job.error,
        result: job.result,
        stdout: job.stdout || undefined
      }};
      resultBox.textContent = JSON.stringify(resultPayload, null, 2);
      const artifacts = form.querySelector(".artifacts");
      artifacts.innerHTML = "";
      for (const artifact of job.artifacts || []) {{
        const link = document.createElement("a");
        link.href = artifact.download_url;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = artifact.label;
        artifacts.appendChild(link);
      }}
    }}

    async function previewForm(form) {{
      try {{
        const payload = await requestJson("/preview", {{
          method: "POST",
          headers: {{"Content-Type": "application/x-www-form-urlencoded"}},
          body: serializeForm(form),
        }});
        form.querySelector(".command-box").textContent = payload.command;
        form.querySelector(".status").innerHTML = "<strong>Status:</strong> preview ready";
      }} catch (error) {{
        form.querySelector(".status").innerHTML = "<strong>Status:</strong> preview error";
        form.querySelector(".result-box").textContent = JSON.stringify({{error: String(error.message)}}, null, 2);
      }}
    }}

    async function pollJob(form, jobId) {{
      try {{
        const payload = await requestJson("/jobs/" + jobId, {{method: "GET"}});
        renderJob(form, payload);
        if (payload.status === "queued" || payload.status === "running") {{
          const timer = setTimeout(() => pollJob(form, jobId), 1000);
          pollTimers.set(form, timer);
          return;
        }}
        pollTimers.delete(form);
      }} catch (error) {{
        form.querySelector(".status").innerHTML = "<strong>Status:</strong> poll error";
        form.querySelector(".result-box").textContent = JSON.stringify({{error: String(error.message)}}, null, 2);
      }}
    }}

    async function submitForm(form, event) {{
      event.preventDefault();
      try {{
        const payload = await requestJson("/jobs", {{
          method: "POST",
          headers: {{"Content-Type": "application/x-www-form-urlencoded"}},
          body: serializeForm(form),
        }});
        renderJob(form, payload);
        if (pollTimers.has(form)) {{
          clearTimeout(pollTimers.get(form));
          pollTimers.delete(form);
        }}
        pollJob(form, payload.job_id);
      }} catch (error) {{
        form.querySelector(".status").innerHTML = "<strong>Status:</strong> submission error";
        form.querySelector(".result-box").textContent = JSON.stringify({{error: String(error.message)}}, null, 2);
      }}
    }}

    for (const form of document.querySelectorAll("form[data-workflow]")) {{
      setHiddenState(form);
      form.querySelector(".preview").addEventListener("click", () => previewForm(form));
      form.addEventListener("submit", (event) => submitForm(form, event));
      const langSelect = form.querySelector("[data-lang-toggle]");
      if (langSelect) {{
        langSelect.addEventListener("change", () => setHiddenState(form));
      }}
    }}
  </script>
</body>
</html>"""


def _make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class GuiHandler(BaseHTTPRequestHandler):
        server_version = "BotOrNotGUI/0.1"

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(_html_page(state))
                return
            if parsed.path == "/health":
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            path_parts = [part for part in parsed.path.split("/") if part]
            if len(path_parts) == 2 and path_parts[0] == "jobs":
                job = state.store.get_job(path_parts[1])
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown job id."})
                    return
                self._send_json(HTTPStatus.OK, _job_payload(job))
                return
            if len(path_parts) == 4 and path_parts[0] == "jobs" and path_parts[2] == "artifacts":
                job = state.store.get_job(path_parts[1])
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown job id."})
                    return
                artifact = next(
                    (candidate for candidate in job.artifacts if candidate.artifact_id == path_parts[3]),
                    None,
                )
                if artifact is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown artifact id."})
                    return
                self._send_file(Path(artifact.path))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                payload = self._read_payload()
                if parsed.path == "/preview":
                    spec = WorkflowSpec.from_mapping(
                        payload,
                        workspace=state.workspace,
                        require_confirmation=False,
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "command": spec.command_preview,
                            "workflow": spec.workflow,
                            "summary": spec.summary,
                        },
                    )
                    return
                if parsed.path == "/jobs":
                    spec = WorkflowSpec.from_mapping(
                        payload,
                        workspace=state.workspace,
                        require_confirmation=True,
                    )
                    job = state.store.create_job(spec)
                    state.runner.submit(spec, job.job_id)
                    snapshot = state.store.get_job(job.job_id)
                    assert snapshot is not None
                    self._send_json(HTTPStatus.ACCEPTED, _job_payload(snapshot))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            except WorkflowValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover - unexpected server failure path
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def log_message(self, format: str, *args: object) -> None:
            return

        def _read_payload(self) -> dict[str, str]:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            content_type = self.headers.get("Content-Type", "")
            if "application/json" in content_type:
                parsed = json.loads(raw_body or "{}")
                return {
                    str(key): "" if value is None else str(value)
                    for key, value in parsed.items()
                }
            parsed_qs = parse_qs(raw_body, keep_blank_values=True)
            return {key: values[-1] if values else "" for key, values in parsed_qs.items()}

        def _send_html(self, body: str) -> None:
            encoded = body.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact file is missing."})
                return
            content_type, _ = mimetypes.guess_type(str(path))
            payload = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{path.name}"',
            )
            self.end_headers()
            self.wfile.write(payload)

    return GuiHandler


def create_server(
    *,
    host: str,
    port: int,
    workspace: str | Path,
    runner_name: str,
) -> tuple[ThreadingHTTPServer, ServerState]:
    workspace_path = Path(workspace).resolve()
    if runner_name not in {"live", "mock"}:
        raise ValueError("runner_name must be 'live' or 'mock'.")
    store = JobStore(runner_name=runner_name)
    runtime_root = Path(tempfile.mkdtemp(prefix="bot-or-not-gui-"))
    if runner_name == "live":
        runner: LiveCliRunner | MockRunner = LiveCliRunner(store)
    else:
        runner = MockRunner(store, runtime_root=runtime_root)
    state = ServerState(
        workspace=workspace_path,
        runner_name=runner_name,
        store=store,
        runner=runner,
        runtime_root=runtime_root,
    )
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    return server, state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the bot-or-not localhost GUI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the localhost web GUI.")
    serve.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    serve.add_argument("--port", type=int, default=8000, help="Port to bind.")
    serve.add_argument(
        "--runner",
        choices=("live", "mock"),
        default="live",
        help="Use live CLI execution or the safe mock runner.",
    )
    serve.add_argument(
        "--workspace",
        default=".",
        help="Base directory used for relative paths and CLI execution.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command != "serve":
        raise ValueError(f"Unsupported GUI command: {args.command}")
    server, state = create_server(
        host=args.host,
        port=args.port,
        workspace=args.workspace,
        runner_name=args.runner,
    )
    address, port = server.server_address
    print(
        f"Serving bot-or-not GUI at http://{address}:{port} "
        f"(runner={state.runner_name}, workspace={state.workspace})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
