from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .schema import ModelBundle


def save_model_bundle(bundle: ModelBundle, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)


def load_model_bundle(path: str | Path) -> ModelBundle:
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"Serialized artifact at {path} is not a ModelBundle.")
    return bundle


def write_detection_file(account_ids: list[str], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    contents = "\n".join(account_ids)
    if contents:
        contents += "\n"
    destination.write_text(contents, encoding="utf-8")


def write_json_file(payload: dict[str, object], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def default_submission_path(team_name: str, lang: str) -> Path:
    safe_team = slugify(team_name) or "team"
    return Path(f"{safe_team}.detections.{lang}.txt")


def make_run_directory(root: str | Path, lang: str, slug: str) -> Path:
    base_dir = Path(root)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_slug = slugify(slug) or "run"
    run_dir = base_dir / f"{timestamp}-{lang}-{safe_slug}"
    suffix = 2
    while run_dir.exists():
        run_dir = base_dir / f"{timestamp}-{lang}-{safe_slug}-{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def ensure_subdir(parent: str | Path, name: str) -> Path:
    path = Path(parent) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("_")


def print_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))
