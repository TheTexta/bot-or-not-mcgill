from __future__ import annotations

import argparse
import json
import mimetypes
import tempfile
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Re-export the established GUI classes for existing callers.
from .gui_workflows import WorkflowSpec, WorkflowValidationError
from .gui_jobs import ArtifactRecord, JobRecord, JobStore, LiveCliRunner, MockRunner
from .gui_page import render_page
from .modeling import TRAIN_MODEL_TYPES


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
    return render_page(
        workspace=state.workspace, runner_name=state.runner_name,
        train_model_types=TRAIN_MODEL_TYPES,
    )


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
