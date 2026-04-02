from __future__ import annotations

import re
from datetime import datetime

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .schema import AccountExample

URL_RE = re.compile(r"https?://\S+")
HASHTAG_RE = re.compile(r"#\w+")
MENTION_RE = re.compile(r"@\w+")
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
REPEAT_RE = re.compile(r"(.)\1{2,}")
RANDOM_STATE = 42

COMMON_ONLY_DISABLED_FEATURE_NAMES = frozenset(
    {
        "tweet_count",
        "z_score",
        "username_len",
        "name_len",
        "description_len",
        "location_len",
        "username_empty",
        "description_empty",
        "location_empty",
        "mean_inter_post_seconds",
        "std_inter_post_seconds",
        "min_inter_post_seconds",
        "max_inter_post_seconds",
        "posting_hour_entropy",
    }
)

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

EXTENDED_FEATURE_NAMES = FEATURE_NAMES + (
    "description_token_count",
    "location_token_count",
    "username_digit_ratio",
    "username_has_digit",
    "username_unique_char_ratio",
    "username_name_exact_match",
    "mean_post_unique_token_ratio",
    "std_post_unique_token_ratio",
    "median_post_chars",
    "median_post_tokens",
    "mean_uppercase_ratio",
    "mean_digit_ratio",
    "mean_punctuation_ratio",
    "mean_exclamation_count",
    "mean_question_count",
    "mean_repeated_character_runs",
    "mean_non_ascii_ratio",
    "share_posts_with_url",
    "share_posts_with_hashtag",
    "share_posts_with_mention",
    "max_url_count",
    "max_hashtag_count",
    "max_mention_count",
    "unique_post_ratio_without_urls",
    "global_unique_token_ratio",
    "mean_word_length",
    "std_word_length",
    "retweet_share",
    "median_inter_post_seconds",
    "burst_inter_post_ratio",
    "long_gap_inter_post_ratio",
    "active_day_per_post_ratio",
    "active_day_count",
    "active_hour_count",
    "active_weekday_count",
    "posting_weekday_entropy",
    "weekend_post_ratio",
    "night_post_ratio",
    "account_span_seconds",
    "posts_per_active_hour",
)

COMMON_ONLY_DISABLED_EXTENDED_FEATURE_NAMES = (
    COMMON_ONLY_DISABLED_FEATURE_NAMES
    | frozenset(
        {
            "description_token_count",
            "location_token_count",
            "username_digit_ratio",
            "username_has_digit",
            "username_unique_char_ratio",
            "username_name_exact_match",
            "median_inter_post_seconds",
            "burst_inter_post_ratio",
            "long_gap_inter_post_ratio",
            "active_day_per_post_ratio",
            "active_day_count",
            "active_hour_count",
            "active_weekday_count",
            "posting_weekday_entropy",
            "weekend_post_ratio",
            "night_post_ratio",
            "account_span_seconds",
            "posts_per_active_hour",
        }
    )
)


class AccountTextExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: list[AccountExample], y: np.ndarray | None = None) -> "AccountTextExtractor":
        return self

    def transform(self, X: list[AccountExample]) -> list[str]:
        return ["\n".join(post.text for post in account.posts) for account in X]


class AccountTextEmbeddingExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        *,
        analyzer: str = "word",
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int | None = None,
        n_components: int = 64,
        lowercase: bool = True,
        min_df: int = 1,
        strip_accents: str | None = "unicode",
        sublinear_tf: bool = True,
        name_prefix: str = "text_embedding",
    ):
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.n_components = n_components
        self.lowercase = lowercase
        self.min_df = min_df
        self.strip_accents = strip_accents
        self.sublinear_tf = sublinear_tf
        self.name_prefix = name_prefix

    def fit(
        self,
        X: list[AccountExample],
        y: np.ndarray | None = None,
    ) -> "AccountTextEmbeddingExtractor":
        documents = _account_documents(X)
        if not any(document.strip() for document in documents):
            self.vectorizer_ = None
            self.projector_ = None
            self.output_dim_ = 1
            return self

        self.vectorizer_ = TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            lowercase=self.lowercase,
            min_df=self.min_df,
            strip_accents=self.strip_accents,
            sublinear_tf=self.sublinear_tf,
        )
        matrix = self.vectorizer_.fit_transform(documents)
        if matrix.shape[1] <= 1:
            self.projector_ = None
            self.output_dim_ = max(1, matrix.shape[1])
            return self

        max_components = min(
            self.n_components,
            matrix.shape[1] - 1,
            max(1, matrix.shape[0] - 1),
        )
        if max_components <= 0:
            self.projector_ = None
            self.output_dim_ = max(1, matrix.shape[1])
            return self

        self.projector_ = TruncatedSVD(n_components=max_components, random_state=RANDOM_STATE)
        self.projector_.fit(matrix)
        self.output_dim_ = max_components
        return self

    def transform(self, X: list[AccountExample]) -> np.ndarray:
        documents = _account_documents(X)
        if getattr(self, "vectorizer_", None) is None:
            return np.zeros((len(X), getattr(self, "output_dim_", 1)), dtype=float)

        matrix = self.vectorizer_.transform(documents)
        if getattr(self, "projector_", None) is None:
            dense = matrix.toarray()
            if dense.shape[1] == 0:
                return np.zeros((len(X), getattr(self, "output_dim_", 1)), dtype=float)
            return np.asarray(dense, dtype=float)

        return np.asarray(self.projector_.transform(matrix), dtype=float)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        output_dim = getattr(self, "output_dim_", self.n_components)
        return np.asarray(
            [f"{self.name_prefix}_{index}" for index in range(output_dim)],
            dtype=object,
        )


class DenseFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, common_features_only: bool = False):
        self.common_features_only = common_features_only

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

        features = [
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
        return _apply_feature_mask(
            features,
            FEATURE_NAMES,
            COMMON_ONLY_DISABLED_FEATURE_NAMES if self.common_features_only else (),
        )


class ExtendedDenseFeatureExtractor(DenseFeatureExtractor):
    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        return np.asarray(EXTENDED_FEATURE_NAMES, dtype=object)

    def _extract_account_features(self, account: AccountExample) -> list[float]:
        base_features = super()._extract_account_features(account)
        texts = [post.text for post in account.posts]
        post_count = max(1, len(texts))

        token_lengths: list[int] = []
        unique_token_ratios: list[float] = []
        char_lengths: list[int] = []
        url_counts: list[int] = []
        hashtag_counts: list[int] = []
        mention_counts: list[int] = []
        uppercase_ratios: list[float] = []
        digit_ratios: list[float] = []
        punctuation_ratios: list[float] = []
        exclamation_counts: list[int] = []
        question_counts: list[int] = []
        repeated_character_runs: list[int] = []
        non_ascii_ratios: list[float] = []
        retweet_flags: list[float] = []
        all_tokens: list[str] = []

        for text in texts:
            tokens = WORD_RE.findall(text.lower())
            char_lengths.append(len(text))
            token_lengths.append(len(tokens))
            unique_token_ratios.append(_safe_ratio(len(set(tokens)), len(tokens)))
            url_counts.append(len(URL_RE.findall(text)))
            hashtag_counts.append(len(HASHTAG_RE.findall(text)))
            mention_counts.append(len(MENTION_RE.findall(text)))
            uppercase_ratios.append(_safe_ratio(sum(char.isupper() for char in text), len(text)))
            digit_ratios.append(_safe_ratio(sum(char.isdigit() for char in text), len(text)))
            punctuation_ratios.append(_safe_ratio(len(PUNCT_RE.findall(text)), len(text)))
            exclamation_counts.append(text.count("!"))
            question_counts.append(text.count("?"))
            repeated_character_runs.append(len(REPEAT_RE.findall(text.lower())))
            non_ascii_ratios.append(_safe_ratio(sum(ord(char) > 127 for char in text), len(text)))
            retweet_flags.append(float(text.lstrip().lower().startswith("rt @")))
            all_tokens.extend(tokens)

        normalized_posts_without_urls = [
            URL_RE.sub("", text).strip().lower() for text in texts if text.strip()
        ]
        unique_posts_without_urls = len(set(normalized_posts_without_urls))
        unique_tokens = len(set(all_tokens))
        word_lengths = [len(token) for token in all_tokens]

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
        weekday_counts = np.zeros(7, dtype=float)
        active_hour_counts = np.zeros(24, dtype=float)
        weekend_posts = 0
        night_posts = 0
        for timestamp in timestamps:
            weekday_counts[timestamp.weekday()] += 1
            active_hour_counts[timestamp.hour] += 1
            if timestamp.weekday() >= 5:
                weekend_posts += 1
            if timestamp.hour < 6:
                night_posts += 1

        active_days = len({timestamp.date() for timestamp in timestamps})
        if len(timestamps) > 1:
            account_span_seconds = (timestamps[-1] - timestamps[0]).total_seconds()
        else:
            account_span_seconds = 0.0

        username = account.profile.username
        normalized_username = "".join(char for char in username.lower() if char.isalnum())
        normalized_name = "".join(char for char in account.profile.name.lower() if char.isalnum())
        description_tokens = WORD_RE.findall(account.profile.description.lower())
        location_tokens = WORD_RE.findall(account.profile.location.lower())

        features = base_features + [
            float(len(description_tokens)),
            float(len(location_tokens)),
            _safe_ratio(sum(char.isdigit() for char in username), len(username)),
            float(any(char.isdigit() for char in username)),
            _safe_ratio(len(set(normalized_username)), len(normalized_username)),
            float(bool(normalized_username) and normalized_username == normalized_name),
            _safe_mean(np.asarray(unique_token_ratios, dtype=float)),
            _safe_std(np.asarray(unique_token_ratios, dtype=float)),
            _safe_median(np.asarray(char_lengths, dtype=float)),
            _safe_median(np.asarray(token_lengths, dtype=float)),
            _safe_mean(np.asarray(uppercase_ratios, dtype=float)),
            _safe_mean(np.asarray(digit_ratios, dtype=float)),
            _safe_mean(np.asarray(punctuation_ratios, dtype=float)),
            _safe_mean(np.asarray(exclamation_counts, dtype=float)),
            _safe_mean(np.asarray(question_counts, dtype=float)),
            _safe_mean(np.asarray(repeated_character_runs, dtype=float)),
            _safe_mean(np.asarray(non_ascii_ratios, dtype=float)),
            _safe_ratio(sum(count > 0 for count in url_counts), post_count),
            _safe_ratio(sum(count > 0 for count in hashtag_counts), post_count),
            _safe_ratio(sum(count > 0 for count in mention_counts), post_count),
            _safe_max(np.asarray(url_counts, dtype=float)),
            _safe_max(np.asarray(hashtag_counts, dtype=float)),
            _safe_max(np.asarray(mention_counts, dtype=float)),
            _safe_ratio(unique_posts_without_urls, post_count),
            _safe_ratio(unique_tokens, len(all_tokens)),
            _safe_mean(np.asarray(word_lengths, dtype=float)),
            _safe_std(np.asarray(word_lengths, dtype=float)),
            _safe_ratio(sum(retweet_flags), post_count),
            _safe_median(inter_post_seconds),
            _safe_ratio(sum(interval < 600 for interval in inter_post_seconds), len(inter_post_seconds)),
            _safe_ratio(sum(interval > 21_600 for interval in inter_post_seconds), len(inter_post_seconds)),
            _safe_ratio(active_days, post_count),
            float(active_days),
            float(np.count_nonzero(active_hour_counts)),
            float(np.count_nonzero(weekday_counts)),
            _entropy(weekday_counts),
            _safe_ratio(weekend_posts, post_count),
            _safe_ratio(night_posts, post_count),
            float(account_span_seconds),
            _safe_ratio(post_count, account_span_seconds / 3_600.0)
            if account_span_seconds > 0
            else float(post_count),
        ]
        return _apply_feature_mask(
            features,
            EXTENDED_FEATURE_NAMES,
            COMMON_ONLY_DISABLED_EXTENDED_FEATURE_NAMES if self.common_features_only else (),
        )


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


def _safe_median(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.median(values))


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _entropy(counts: np.ndarray) -> float:
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-np.sum(probabilities * np.log2(probabilities + np.finfo(float).eps)))


def _apply_feature_mask(
    values: list[float],
    names: tuple[str, ...],
    disabled_names: frozenset[str] | set[str] | tuple[str, ...],
) -> list[float]:
    if not disabled_names:
        return values
    disabled = set(disabled_names)
    return [0.0 if name in disabled else float(value) for name, value in zip(names, values, strict=True)]


def _account_documents(accounts: list[AccountExample]) -> list[str]:
    return ["\n".join(post.text for post in account.posts) for account in accounts]
