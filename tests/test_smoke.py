from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from bot_or_not.data import AuxiliarySource, CompetitionLanguageData, LabeledDatasetSource
from bot_or_not import compete as compete_cli
from bot_or_not import evaluate as evaluate_cli
from bot_or_not import predict as predict_cli
from bot_or_not import train as train_cli
from bot_or_not.modeling import SELECTION_RULE_VERSION
from bot_or_not.schema import AccountExample, DatasetBundle, ModelBundle, PostRecord, UserProfile


def test_train_cli_contract_writes_model_and_summary(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    dataset = _make_dataset_bundle(dataset_id=30, lang="en", source_path="primary-en.json")
    bundle = _make_model_bundle(lang="en", dataset_id=30)
    model_path = tmp_path / "english-model.joblib"

    monkeypatch.setattr(train_cli, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(train_cli, "ensure_unique_account_ids", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_cli, "train_model_bundle", lambda *args, **kwargs: bundle)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.train",
            "--dataset-json",
            "data/practice/english/dataset.posts&users.30.json",
            "--labels",
            "data/practice/english/dataset.bots.30.txt",
            "--lang",
            "en",
            "--model-out",
            str(model_path),
        ],
    )

    train_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert model_path.exists()
    assert payload["model_out"] == str(model_path)
    assert payload["lang"] == "en"
    assert payload["selected_model_type"] == "histgb"
    assert payload["threshold"] == bundle.threshold
    assert payload["selection_rule_version"] == SELECTION_RULE_VERSION


def test_predict_cli_contract_writes_submission_file(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    bundle = _make_model_bundle(lang="en", dataset_id=30)
    dataset = _make_dataset_bundle(dataset_id=30, lang="en", source_path="primary-en.json")
    output_path = tmp_path / "demo-team.detections.en.txt"

    monkeypatch.setattr(predict_cli, "load_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(predict_cli, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(predict_cli, "predict_bot_ids", lambda *args, **kwargs: ["user-1"])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.predict",
            "--dataset-json",
            "data/practice/english/dataset.posts&users.30.json",
            "--model",
            "models/english-best.joblib",
            "--team-name",
            "demo-team",
            "--output",
            str(output_path),
        ],
    )

    predict_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert output_path.read_text(encoding="utf-8") == "user-1\n"
    assert payload["output"] == str(output_path)
    assert payload["selected_model_type"] == "histgb"
    assert payload["predicted_positive_count"] == 1


def test_evaluate_cli_contract_emits_json_payload(monkeypatch, capsys) -> None:
    bundle = _make_model_bundle(lang="fr", dataset_id=31)
    dataset = _make_dataset_bundle(dataset_id=31, lang="fr", source_path="primary-fr.json")
    evaluation = {
        "dataset_id": 31,
        "dataset_lang": "fr",
        "selected_model_type": "histgb",
        "evaluation_scope": "primary_dataset_refit",
        "selected_holdout": {"holdout_account_count": 2},
        "utility": 8,
        "fp": 0,
    }

    monkeypatch.setattr(evaluate_cli, "load_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(evaluate_cli, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(evaluate_cli, "evaluate_model_bundle", lambda *args, **kwargs: evaluation)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.evaluate",
            "--dataset-json",
            "data/practice/french/dataset.posts&users.31.json",
            "--labels",
            "data/practice/french/dataset.bots.31.txt",
            "--model",
            "models/french-best.joblib",
        ],
    )

    evaluate_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert payload["dataset_id"] == 31
    assert payload["dataset_lang"] == "fr"
    assert payload["utility"] == 8
    assert payload["selected_holdout"]["holdout_account_count"] == 2


def test_compete_single_language_contract_creates_practice_and_final_artifacts(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    dataset = _make_dataset_bundle(dataset_id=30, lang="en", source_path="primary-en.json")
    bundle = _make_model_bundle(lang="en", dataset_id=30)
    runs_root = tmp_path / "runs"

    monkeypatch.setattr(compete_cli, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(compete_cli, "ensure_unique_account_ids", lambda *args, **kwargs: None)
    monkeypatch.setattr(compete_cli, "load_auxiliary_sources", lambda *args, **kwargs: ())
    monkeypatch.setattr(compete_cli, "train_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(compete_cli, "predict_bot_ids", lambda *args, **kwargs: ["user-1", "user-3"])
    monkeypatch.setattr(
        compete_cli,
        "evaluate_model_bundle",
        lambda *args, **kwargs: {
            "dataset_id": 30,
            "dataset_lang": "en",
            "selected_model_type": "histgb",
            "utility": 10,
            "fp": 0,
        },
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "practice",
            "--lang",
            "en",
            "--dataset-json",
            "data/practice/english/dataset.posts&users.30.json",
            "--labels",
            "data/practice/english/dataset.bots.30.txt",
            "--run-dir",
            str(runs_root),
            "--team-name",
            "demo-team",
        ],
    )

    compete_cli.main()
    practice_output = capsys.readouterr()
    practice_payload = json.loads(practice_output.out)
    practice_run_dir = Path(practice_payload["run_dir"])

    assert practice_payload["selected_model_type"] == "histgb"
    assert (practice_run_dir / "best-model.joblib").exists()
    assert (practice_run_dir / "selection-report.json").exists()
    assert (practice_run_dir / "evaluation-report.json").exists()
    assert (practice_run_dir / "demo-team.detections.en.txt").read_text(encoding="utf-8") == "user-1\nuser-3\n"

    monkeypatch.setattr(compete_cli, "load_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "final",
            "--lang",
            "en",
            "--dataset-json",
            "data/practice/english/dataset.posts&users.30.json",
            "--model",
            str(practice_run_dir / "best-model.joblib"),
            "--team-name",
            "demo-team-final",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    final_output = capsys.readouterr()
    final_payload = json.loads(final_output.out)
    final_run_dir = Path(final_payload["run_dir"])

    assert final_payload["selected_model_type"] == "histgb"
    assert (final_run_dir / "best-model.joblib").exists()
    assert (final_run_dir / "selection-report.json").exists()
    assert (final_run_dir / "prediction-report.json").exists()
    assert (final_run_dir / "demo-team-final.detections.en.txt").exists()


def test_compete_bilingual_contract_creates_nested_artifacts(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    dataset_en = _make_dataset_bundle(dataset_id=30, lang="en", source_path="primary-en.json")
    dataset_fr = _make_dataset_bundle(dataset_id=31, lang="fr", source_path="primary-fr.json")
    bundle_en = _make_model_bundle(lang="en", dataset_id=30)
    bundle_fr = _make_model_bundle(lang="fr", dataset_id=31)
    runs_root = tmp_path / "runs"

    def load_dataset(*args, **kwargs):
        expected_lang = kwargs.get("expected_lang")
        return dataset_fr if expected_lang == "fr" else dataset_en

    def train_bundle(dataset_arg, *args, **kwargs):
        return bundle_fr if dataset_arg.lang == "fr" else bundle_en

    def load_bundle(path: str | Path):
        return bundle_fr if "/fr/" in str(path) else bundle_en

    monkeypatch.setattr(compete_cli, "load_dataset", load_dataset)
    monkeypatch.setattr(compete_cli, "train_model_bundle", train_bundle)
    monkeypatch.setattr(compete_cli, "predict_bot_ids", lambda bundle, dataset: [dataset.accounts[0].account_id])
    monkeypatch.setattr(
        compete_cli,
        "evaluate_model_bundle",
        lambda bundle, dataset: {
            "dataset_id": dataset.dataset_id,
            "dataset_lang": dataset.lang,
            "selected_model_type": bundle.selected_model_type,
            "utility": 6,
            "fp": 0,
        },
    )
    monkeypatch.setattr(compete_cli, "load_model_bundle", load_bundle)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "practice",
            "--lang",
            "both",
            "--dataset-json-en",
            "data/practice/english/dataset.posts&users.30.json",
            "--labels-en",
            "data/practice/english/dataset.bots.30.txt",
            "--dataset-json-fr",
            "data/practice/french/dataset.posts&users.31.json",
            "--labels-fr",
            "data/practice/french/dataset.bots.31.txt",
            "--team-name",
            "demo-team",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    practice_output = capsys.readouterr()
    practice_payload = json.loads(practice_output.out)
    practice_run_dir = Path(practice_payload["run_dir"])

    assert practice_payload["lang"] == "both"
    assert (practice_run_dir / "summary.json").exists()
    assert (practice_run_dir / "en" / "best-model.joblib").exists()
    assert (practice_run_dir / "fr" / "best-model.joblib").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "final",
            "--lang",
            "both",
            "--dataset-json-en",
            "data/practice/english/dataset.posts&users.30.json",
            "--model-en",
            str(practice_run_dir / "en" / "best-model.joblib"),
            "--dataset-json-fr",
            "data/practice/french/dataset.posts&users.31.json",
            "--model-fr",
            str(practice_run_dir / "fr" / "best-model.joblib"),
            "--team-name",
            "demo-team-final",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    final_output = capsys.readouterr()
    final_payload = json.loads(final_output.out)
    final_run_dir = Path(final_payload["run_dir"])

    assert final_payload["lang"] == "both"
    assert (final_run_dir / "summary.json").exists()
    assert (final_run_dir / "en" / "prediction-report.json").exists()
    assert (final_run_dir / "fr" / "prediction-report.json").exists()


def test_compete_single_language_final_auto_discovers_root_dataset(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    dataset = _make_dataset_bundle(dataset_id=36, lang="en", source_path="dataset.posts&users.7.json")
    bundle = _make_model_bundle(lang="en", dataset_id=9101)
    runs_root = tmp_path / "runs"
    discovered_langs: list[str] = []
    loaded_paths: list[str] = []

    monkeypatch.setattr(compete_cli, "load_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(compete_cli, "predict_bot_ids", lambda *args, **kwargs: ["user-1"])

    def discover_dataset_json(base_dir, *, lang: str) -> str:
        discovered_langs.append(lang)
        assert Path(base_dir) == Path.cwd()
        return "dataset.posts&users.7.json"

    def load_dataset(path, *args, **kwargs):
        loaded_paths.append(str(path))
        return dataset

    monkeypatch.setattr(compete_cli, "discover_root_final_dataset_json", discover_dataset_json)
    monkeypatch.setattr(compete_cli, "load_dataset", load_dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "final",
            "--lang",
            "en",
            "--model",
            "models/english-best.joblib",
            "--team-name",
            "demo-team-final",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert discovered_langs == ["en"]
    assert loaded_paths == ["dataset.posts&users.7.json"]
    assert payload["dataset_json"] == "dataset.posts&users.7.json"


def test_compete_bilingual_final_auto_discovers_root_datasets(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    dataset_en = _make_dataset_bundle(dataset_id=36, lang="en", source_path="dataset.posts&users.7.json")
    dataset_fr = _make_dataset_bundle(dataset_id=37, lang="fr", source_path="dataset.posts&users.8.json")
    bundle_en = _make_model_bundle(lang="en", dataset_id=9101)
    bundle_fr = _make_model_bundle(lang="fr", dataset_id=9102)
    runs_root = tmp_path / "runs"
    discovered_langs: list[str] = []
    loaded_paths: list[tuple[str, str | None]] = []

    def discover_dataset_json(base_dir, *, lang: str) -> str:
        discovered_langs.append(lang)
        assert Path(base_dir) == Path.cwd()
        return "dataset.posts&users.8.json" if lang == "fr" else "dataset.posts&users.7.json"

    def load_dataset(path, *args, **kwargs):
        expected_lang = kwargs.get("expected_lang")
        loaded_paths.append((str(path), expected_lang))
        return dataset_fr if expected_lang == "fr" else dataset_en

    def load_bundle(path: str | Path):
        return bundle_fr if "fr" in str(path) else bundle_en

    monkeypatch.setattr(compete_cli, "discover_root_final_dataset_json", discover_dataset_json)
    monkeypatch.setattr(compete_cli, "load_dataset", load_dataset)
    monkeypatch.setattr(compete_cli, "load_model_bundle", load_bundle)
    monkeypatch.setattr(compete_cli, "predict_bot_ids", lambda bundle, dataset: [dataset.accounts[0].account_id])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "final",
            "--lang",
            "both",
            "--model-en",
            "models/english-best.joblib",
            "--model-fr",
            "models/french-best.joblib",
            "--team-name",
            "demo-team-final",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert discovered_langs == ["en", "fr"]
    assert loaded_paths == [
        ("dataset.posts&users.7.json", "en"),
        ("dataset.posts&users.8.json", "fr"),
    ]
    assert payload["languages"]["en"]["dataset_json"] == "dataset.posts&users.7.json"
    assert payload["languages"]["fr"]["dataset_json"] == "dataset.posts&users.8.json"


def test_compete_optimize_single_language_creates_selection_and_practice_reports(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    competition_data = _make_competition_language_data(lang="en")
    bundle = _make_model_bundle(lang="en", dataset_id=9101)
    runs_root = tmp_path / "runs"

    monkeypatch.setattr(
        compete_cli,
        "discover_competition_language_data",
        lambda *args, **kwargs: competition_data,
    )
    monkeypatch.setattr(compete_cli, "train_model_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(
        compete_cli,
        "evaluate_model_bundle",
        lambda *args, **kwargs: {
            "dataset_id": 30,
            "dataset_lang": "en",
            "selected_model_type": "histgb",
            "evaluation_scope": "labeled_dataset",
            "utility": 12,
            "fp": 0,
        },
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "optimize",
            "--lang",
            "en",
            "--data-root",
            "data",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)
    run_dir = Path(payload["run_dir"])

    assert payload["mode"] == "optimize"
    assert payload["selected_model_type"] == "histgb"
    assert (run_dir / "best-model.joblib").exists()
    assert (run_dir / "selection-report.json").exists()
    assert (run_dir / "practice-evaluation-report.json").exists()


def test_compete_optimize_bilingual_creates_nested_artifacts(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    en_data = _make_competition_language_data(lang="en")
    fr_data = _make_competition_language_data(lang="fr")
    bundle_en = _make_model_bundle(lang="en", dataset_id=9101)
    bundle_fr = _make_model_bundle(lang="fr", dataset_id=9102)
    runs_root = tmp_path / "runs"

    def discover_language_data(*args, **kwargs):
        return fr_data if kwargs["lang"] == "fr" else en_data

    def train_bundle(dataset_arg, *args, **kwargs):
        return bundle_fr if dataset_arg.lang == "fr" else bundle_en

    monkeypatch.setattr(compete_cli, "discover_competition_language_data", discover_language_data)
    monkeypatch.setattr(compete_cli, "train_model_bundle", train_bundle)
    monkeypatch.setattr(
        compete_cli,
        "evaluate_model_bundle",
        lambda bundle, dataset: {
            "dataset_id": dataset.dataset_id,
            "dataset_lang": dataset.lang,
            "selected_model_type": bundle.selected_model_type,
            "evaluation_scope": "labeled_dataset",
            "utility": 9,
            "fp": 0,
        },
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "optimize",
            "--lang",
            "both",
            "--data-root",
            "data",
            "--run-dir",
            str(runs_root),
        ],
    )

    compete_cli.main()
    output = capsys.readouterr()
    payload = json.loads(output.out)
    run_dir = Path(payload["run_dir"])

    assert payload["mode"] == "optimize"
    assert payload["lang"] == "both"
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "en" / "selection-report.json").exists()
    assert (run_dir / "fr" / "practice-evaluation-report.json").exists()


def test_compete_optimize_pan_sweep_enforces_common_features_and_weights(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    competition_data = _make_competition_language_data(lang="en")
    runs_root = tmp_path / "runs"
    pan_dataset = _make_dataset_bundle(dataset_id=2019, lang="en", source_path="pan19-en.json")
    pan_source = AuxiliarySource(
        name="pan19-en",
        dataset=pan_dataset,
        dataset_json="pan19-en.json",
        labels_path="pan19-en.txt",
    )
    train_calls: list[dict[str, object]] = []

    def train_bundle(dataset_arg, *args, **kwargs):
        train_calls.append(
            {
                "auxiliary_weight": kwargs.get("auxiliary_weight"),
                "auxiliary_common_features_only": kwargs.get("auxiliary_common_features_only"),
                "auxiliary_sources": kwargs.get("auxiliary_sources", ()),
            }
        )
        return _make_model_bundle(lang=dataset_arg.lang, dataset_id=dataset_arg.dataset_id)

    monkeypatch.setattr(
        compete_cli,
        "discover_competition_language_data",
        lambda *args, **kwargs: competition_data,
    )
    monkeypatch.setattr(compete_cli, "load_auxiliary_sources", lambda *args, **kwargs: (pan_source,))
    monkeypatch.setattr(compete_cli, "train_model_bundle", train_bundle)
    monkeypatch.setattr(
        compete_cli,
        "evaluate_model_bundle",
        lambda bundle, dataset: {
            "dataset_id": dataset.dataset_id,
            "dataset_lang": dataset.lang,
            "selected_model_type": bundle.selected_model_type,
            "evaluation_scope": "labeled_dataset",
            "utility": 12,
            "fp": 0,
        },
    )
    manifest_path = tmp_path / "pan-manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bot_or_not.compete",
            "optimize",
            "--lang",
            "en",
            "--data-root",
            "data",
            "--run-dir",
            str(runs_root),
            "--pan-sweep",
            "--pan-manifest",
            str(manifest_path),
        ],
    )

    compete_cli.main()
    _ = capsys.readouterr()

    assert len(train_calls) == 4
    assert train_calls[0]["auxiliary_sources"] == ()
    assert [call["auxiliary_weight"] for call in train_calls[1:]] == [0.1, 0.25, 0.5]
    assert all(call["auxiliary_common_features_only"] is True for call in train_calls[1:])
    assert all(call["auxiliary_sources"] == (pan_source,) for call in train_calls[1:])


def test_compete_optimize_pan_sweep_reports_missing_normalized_pan_file(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "self_collected" / "english" / "aux-manifest.pan19-en.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "lang": "en",
                "sources": [
                    {
                        "name": "pan19-en",
                        "dataset_json": str(tmp_path / "missing-pan.json"),
                        "labels": str(tmp_path / "missing-pan.txt"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing: .*missing-pan.json"):
        compete_cli._load_pan_auxiliary_sources(
            data_root=tmp_path / "data",
            manifest_override=None,
        )


def _make_model_bundle(*, lang: str, dataset_id: int) -> ModelBundle:
    return ModelBundle(
        lang=lang,
        selected_model_type="histgb",
        feature_version="v3",
        estimator={"kind": "mock"},
        threshold=0.61,
        training_dataset_ids=(dataset_id,),
        metric_summary={
            "primary_dataset_id": dataset_id,
            "selected_model_type": "histgb",
            "selected_holdout": {"holdout_account_count": 2},
            "auxiliary_sources": [],
        },
        candidate_summaries={
            "histgb": {
                "model_type": "histgb",
                "feature_version": "v3",
                "folds": 5,
                "threshold": 0.61,
                "overall": {"utility": 10, "fp": 0},
                "per_fold": [],
            }
        },
        selection_rule_version=SELECTION_RULE_VERSION,
        created_at_utc="2026-04-02T00:00:00+00:00",
    )


def _make_dataset_bundle(*, dataset_id: int, lang: str, source_path: str) -> DatasetBundle:
    return DatasetBundle(
        dataset_id=dataset_id,
        lang=lang,
        metadata={"source": "test"},
        accounts=(
            AccountExample(
                account_id="user-1",
                lang=lang,
                profile=UserProfile(
                    account_id="user-1",
                    username="user1",
                    name="User One",
                    description="",
                    location="",
                    tweet_count=2,
                    z_score=1.0,
                ),
                posts=(
                    PostRecord(
                        post_id="post-1",
                        author_id="user-1",
                        text="first post",
                        created_at="2024-03-16T01:00:00.000Z",
                        lang=lang,
                    ),
                    PostRecord(
                        post_id="post-2",
                        author_id="user-1",
                        text="second post",
                        created_at="2024-03-16T02:00:00.000Z",
                        lang=lang,
                    ),
                ),
                label=1,
            ),
            AccountExample(
                account_id="user-3",
                lang=lang,
                profile=UserProfile(
                    account_id="user-3",
                    username="user3",
                    name="User Three",
                    description="",
                    location="",
                    tweet_count=1,
                    z_score=-1.0,
                ),
                posts=(
                    PostRecord(
                        post_id="post-3",
                        author_id="user-3",
                        text="third post",
                        created_at="2024-03-16T03:00:00.000Z",
                        lang=lang,
                    ),
                ),
                label=0,
            ),
        ),
        source_path=source_path,
    )


def _make_competition_language_data(*, lang: str) -> CompetitionLanguageData:
    official_dataset_id = 9102 if lang == "fr" else 9101
    practice_dataset_id = 31 if lang == "fr" else 30
    official_source_ids = (2, 4, 6) if lang == "fr" else (1, 3, 5)
    official_sources = tuple(
        LabeledDatasetSource(
            dataset=_make_unique_dataset_bundle(
                dataset_id=dataset_id,
                lang=lang,
                source_path=f"official-{lang}-{dataset_id}.json",
                account_prefix=f"official-{lang}-{dataset_id}",
            ),
            dataset_json=f"data/official/{lang}/{dataset_id}.json",
            labels_path=f"data/official/{lang}/{dataset_id}.txt",
        )
        for dataset_id in official_source_ids
    )
    practice_source = LabeledDatasetSource(
        dataset=_make_unique_dataset_bundle(
            dataset_id=practice_dataset_id,
            lang=lang,
            source_path=f"practice-{lang}.json",
            account_prefix=f"practice-{lang}",
        ),
        dataset_json=f"data/practice/{lang}.json",
        labels_path=f"data/practice/{lang}.txt",
    )
    combined_accounts = tuple(
        account for source in official_sources for account in source.dataset.accounts
    )
    return CompetitionLanguageData(
        lang=lang,
        official_sources=official_sources,
        official_dataset=DatasetBundle(
            dataset_id=official_dataset_id,
            lang=lang,
            metadata={"source": "test"},
            accounts=combined_accounts,
            source_path=f"official-{lang}-combined.json",
        ),
        grouped_validation_fold_ids=(0, 0, 1, 1, 2, 2),
        grouped_validation_dataset_ids=official_source_ids,
        practice_source=practice_source,
    )


def _make_unique_dataset_bundle(
    *,
    dataset_id: int,
    lang: str,
    source_path: str,
    account_prefix: str,
) -> DatasetBundle:
    return DatasetBundle(
        dataset_id=dataset_id,
        lang=lang,
        metadata={"source": "test"},
        accounts=(
            AccountExample(
                account_id=f"{account_prefix}-bot",
                lang=lang,
                profile=UserProfile(
                    account_id=f"{account_prefix}-bot",
                    username=f"{account_prefix}-bot",
                    name="Bot Account",
                    description="",
                    location="",
                    tweet_count=2,
                    z_score=1.0,
                ),
                posts=(
                    PostRecord(
                        post_id=f"{account_prefix}-post-1",
                        author_id=f"{account_prefix}-bot",
                        text=f"{account_prefix} first post",
                        created_at="2024-03-16T01:00:00.000Z",
                        lang=lang,
                    ),
                    PostRecord(
                        post_id=f"{account_prefix}-post-2",
                        author_id=f"{account_prefix}-bot",
                        text=f"{account_prefix} second post",
                        created_at="2024-03-16T02:00:00.000Z",
                        lang=lang,
                    ),
                ),
                label=1,
            ),
            AccountExample(
                account_id=f"{account_prefix}-human",
                lang=lang,
                profile=UserProfile(
                    account_id=f"{account_prefix}-human",
                    username=f"{account_prefix}-human",
                    name="Human Account",
                    description="",
                    location="",
                    tweet_count=1,
                    z_score=-1.0,
                ),
                posts=(
                    PostRecord(
                        post_id=f"{account_prefix}-post-3",
                        author_id=f"{account_prefix}-human",
                        text=f"{account_prefix} third post",
                        created_at="2024-03-16T03:00:00.000Z",
                        lang=lang,
                    ),
                ),
                label=0,
            ),
        ),
        source_path=source_path,
    )
