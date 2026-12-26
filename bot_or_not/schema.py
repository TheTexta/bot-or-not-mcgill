from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PostRecord:
    post_id: str
    author_id: str
    text: str
    created_at: str
    lang: str
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class UserProfile:
    account_id: str
    username: str
    name: str
    description: str
    location: str
    tweet_count: int
    z_score: float
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class AccountExample:
    account_id: str
    lang: str
    profile: UserProfile
    posts: tuple[PostRecord, ...]
    label: int | None = None


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    dataset_id: int
    lang: str
    metadata: dict[str, Any]
    accounts: tuple[AccountExample, ...]
    source_path: str


@dataclass(slots=True)
class ModelBundle:
    lang: str
    selected_model_type: str
    feature_version: str
    estimator: Any
    threshold: float
    training_dataset_ids: tuple[int, ...]
    metric_summary: dict[str, Any]
    candidate_summaries: dict[str, dict[str, Any]]
    selection_rule_version: str
    created_at_utc: str

    @property
    def model_type(self) -> str:
        return self.selected_model_type
