from __future__ import annotations

from bot_or_not.features import (
    AccountTextEmbeddingExtractor,
    DenseFeatureExtractor,
    ExtendedDenseFeatureExtractor,
)
from bot_or_not.schema import AccountExample, PostRecord, UserProfile


def test_common_features_only_masks_profile_and_timing_signals() -> None:
    account = AccountExample(
        account_id="user-1",
        lang="en",
        profile=UserProfile(
            account_id="user-1",
            username="user123",
            name="User One",
            description="hello world",
            location="Montreal",
            tweet_count=2,
            z_score=1.5,
        ),
        posts=(
            PostRecord(
                post_id="post-1",
                author_id="user-1",
                text="RT @alpha Check this out https://example.com #tag",
                created_at="2024-03-16T01:00:00.000Z",
                lang="en",
            ),
            PostRecord(
                post_id="post-2",
                author_id="user-1",
                text="Another post with punctuation!!!",
                created_at="2024-03-17T15:00:00.000Z",
                lang="en",
            ),
        ),
        label=1,
    )

    dense_extractor = DenseFeatureExtractor(common_features_only=True)
    dense_values = dense_extractor.transform([account])[0]
    dense = dict(zip(dense_extractor.get_feature_names_out().tolist(), dense_values.tolist(), strict=True))

    assert dense["tweet_count"] == 0.0
    assert dense["description_len"] == 0.0
    assert dense["mean_inter_post_seconds"] == 0.0
    assert dense["mean_url_count"] > 0.0

    extended_extractor = ExtendedDenseFeatureExtractor(common_features_only=True)
    extended_values = extended_extractor.transform([account])[0]
    extended = dict(
        zip(
            extended_extractor.get_feature_names_out().tolist(),
            extended_values.tolist(),
            strict=True,
        )
    )

    assert extended["username_has_digit"] == 0.0
    assert extended["active_day_count"] == 0.0
    assert extended["retweet_share"] > 0.0


def test_account_text_embedding_extractor_returns_dense_projection() -> None:
    accounts = [
        AccountExample(
            account_id=f"user-{index}",
            lang="en",
            profile=UserProfile(
                account_id=f"user-{index}",
                username=f"user-{index}",
                name=f"User {index}",
                description="",
                location="",
                tweet_count=2,
                z_score=float(index),
            ),
            posts=(
                PostRecord(
                    post_id=f"post-{index}-1",
                    author_id=f"user-{index}",
                    text=f"hello world topic token{index}",
                    created_at="2024-03-16T01:00:00.000Z",
                    lang="en",
                ),
                PostRecord(
                    post_id=f"post-{index}-2",
                    author_id=f"user-{index}",
                    text=f"second post motif token{index}",
                    created_at="2024-03-16T02:00:00.000Z",
                    lang="en",
                ),
            ),
            label=index % 2,
        )
        for index in range(4)
    ]

    extractor = AccountTextEmbeddingExtractor(
        analyzer="word",
        ngram_range=(1, 2),
        n_components=3,
        name_prefix="word_embedding",
    )
    transformed = extractor.fit_transform(accounts)

    assert transformed.shape == (4, 3)
    assert transformed.dtype == float
    assert extractor.get_feature_names_out().tolist() == [
        "word_embedding_0",
        "word_embedding_1",
        "word_embedding_2",
    ]
