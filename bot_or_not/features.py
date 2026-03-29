from __future__ import annotations

import re
from datetime import datetime

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .schema import AccountExample

URL_RE = re.compile(r"https?://\S+")
HASHTAG_RE = re.compile(r"#\w+")
MENTION_RE = re.compile(r"@\w+")

FEATURE_NAMES = (
    "tweet_count",
    "z_score",
    "username_len",
    "name_len",
    "description_len",
    "location_len",
    "username_empty",
    "description_empty",
    "location_empty",
    "mean_post_chars",
    "std_post_chars",
    "mean_post_tokens",
    "std_post_tokens",
    "mean_url_count",
    "mean_hashtag_count",
    "mean_mention_count",
    "duplicate_post_ratio",
    "unique_post_ratio",
    "mean_inter_post_seconds",
    "std_inter_post_seconds",
    "min_inter_post_seconds",
    "max_inter_post_seconds",
    "posting_hour_entropy",
)


class AccountTextExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: list[AccountExample], y: np.ndarray | None = None) -> "AccountTextExtractor":
        return self

    def transform(self, X: list[AccountExample]) -> list[str]:
        return ["\n".join(post.text for post in account.posts) for account in X]


class DenseFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: list[AccountExample], y: np.ndarray | None = None) -> "DenseFeatureExtractor":
        return self

    def transform(self, X: list[AccountExample]) -> np.ndarray:
        rows = [self._extract_account_features(account) for account in X]
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        return np.asarray(FEATURE_NAMES, dtype=object)

    def _extract_account_features(self, account: AccountExample) -> list[float]:
        texts = [post.text for post in account.posts]
        post_lengths = np.asarray([len(text) for text in texts], dtype=float)
        token_lengths = np.asarray([len(text.split()) for text in texts], dtype=float)
        url_counts = np.asarray([len(URL_RE.findall(text)) for text in texts], dtype=float)
        hashtag_counts = np.asarray([len(HASHTAG_RE.findall(text)) for text in texts], dtype=float)
        mention_counts = np.asarray([len(MENTION_RE.findall(text)) for text in texts], dtype=float)

        normalized_posts = [text.strip().lower() for text in texts if text.strip()]
        unique_posts = len(set(normalized_posts))
        post_count = max(1, len(texts))
        duplicate_post_ratio = 1.0 - (unique_posts / post_count)
        unique_post_ratio = unique_posts / post_count

        timestamps = [
            datetime.fromisoformat(post.created_at.replace("Z", "+00:00")) for post in account.posts
        ]
        inter_post_seconds = np.asarray(
            [
                (current - previous).total_seconds()
                for previous, current in zip(timestamps, timestamps[1:])
            ],
            dtype=float,
        )
        hour_counts = np.zeros(24, dtype=float)
        for timestamp in timestamps:
            hour_counts[timestamp.hour] += 1

        return [
            float(account.profile.tweet_count),
            float(account.profile.z_score),
            float(len(account.profile.username)),
            float(len(account.profile.name)),
            float(len(account.profile.description)),
            float(len(account.profile.location)),
            float(not account.profile.username.strip()),
            float(not account.profile.description.strip()),
            float(not account.profile.location.strip()),
            _safe_mean(post_lengths),
            _safe_std(post_lengths),
            _safe_mean(token_lengths),
            _safe_std(token_lengths),
            _safe_mean(url_counts),
            _safe_mean(hashtag_counts),
            _safe_mean(mention_counts),
            float(duplicate_post_ratio),
            float(unique_post_ratio),
            _safe_mean(inter_post_seconds),
            _safe_std(inter_post_seconds),
            _safe_min(inter_post_seconds),
            _safe_max(inter_post_seconds),
            _entropy(hour_counts),
        ]


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def _safe_std(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.std(values))


def _safe_min(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.min(values))


def _safe_max(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.max(values))


def _entropy(counts: np.ndarray) -> float:
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-np.sum(probabilities * np.log2(probabilities + np.finfo(float).eps)))
