"""Workflow form validation and shell-free CLI argument construction."""
from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from .modeling import TRAIN_MODEL_TYPES


class WorkflowValidationError(ValueError):
    pass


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
