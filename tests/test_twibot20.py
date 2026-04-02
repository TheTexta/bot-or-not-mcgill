from __future__ import annotations

from bot_or_not.normalize_twibot20 import normalize_twibot20_records


def test_normalize_twibot20_records_maps_fields_and_derives_counts() -> None:
    raw_records = [
        {
            "ID": "123",
            "label": "1",
            "profile": {
                "screen_name": "alpha_bot",
                "name": "Alpha Bot",
                "description": None,
                "location": "internet",
            },
            "tweet": [
                "first post",
                {
                    "id": "tweet-2",
                    "text": "second post",
                    "created_at": "Fri Feb 01 13:00:00 +0000 2019",
                    "lang": "en",
                },
            ],
            "domain": ["bot", "benchmark"],
        },
        {
            "ID": "456",
            "label": 0,
            "profile": {
                "username": "beta_human",
                "name": "Beta Human",
                "description": "hello",
                "location": None,
            },
            "tweet": [{"id": "tweet-3", "text": "human post"}],
            "domain": "human",
        },
    ]

    payload, bot_ids, dataset_card = normalize_twibot20_records(
        raw_records,
        dataset_id=1020,
        source_files=["raw-train.json"],
    )

    assert payload["id"] == 1020
    assert payload["lang"] == "en"
    assert payload["metadata"]["source_name"] == "twibot20-en"
    assert payload["metadata"]["normalization"]["placeholder_timestamps_used"] is True
    assert sorted(payload["metadata"]["domains"]) == ["benchmark", "bot", "human"]

    users = {user["id"]: user for user in payload["users"]}
    assert set(users) == {"twibot20-en:123", "twibot20-en:456"}
    assert users["twibot20-en:123"]["tweet_count"] == 2
    assert users["twibot20-en:456"]["tweet_count"] == 1
    assert users["twibot20-en:123"]["z_score"] == 1.0
    assert users["twibot20-en:456"]["z_score"] == -1.0
    assert users["twibot20-en:123"]["description"] == ""
    assert users["twibot20-en:456"]["location"] == ""

    first_post = payload["posts"][0]
    assert first_post["id"] == "twibot20-en:post:123-0"
    assert first_post["author_id"] == "twibot20-en:123"
    assert first_post["created_at"] == "1970-01-01T00:00:00.000Z"

    second_post = payload["posts"][1]
    assert second_post["created_at"] == "2019-02-01T13:00:00.000Z"
    assert second_post["id"] == "twibot20-en:post:tweet-2"

    assert bot_ids == ["twibot20-en:123"]
    assert dataset_card["record_counts"]["accounts"] == 2
    assert dataset_card["record_counts"]["bots"] == 1
