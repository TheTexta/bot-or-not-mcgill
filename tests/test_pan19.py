from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from bot_or_not.normalize_pan19 import normalize_pan19_zip


def test_normalize_pan19_zip_maps_xml_and_truth(tmp_path: Path) -> None:
    archive_path = tmp_path / "pan19-training.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "pan19-author-profiling-training-2019-02-18/en/truth.txt",
            "\n".join(
                [
                    "author-a:::bot:::bot",
                    "author-b:::human:::female",
                ]
            ),
        )
        archive.writestr(
            "pan19-author-profiling-training-2019-02-18/en/author-a.xml",
            (
                '<author lang="en"><documents>'
                "<document><![CDATA[first bot tweet]]></document>"
                "<document><![CDATA[second bot tweet]]></document>"
                "</documents></author>"
            ),
        )
        archive.writestr(
            "pan19-author-profiling-training-2019-02-18/en/author-b.xml",
            (
                '<author lang="en"><documents>'
                "<document><![CDATA[first human tweet]]></document>"
                "</documents></author>"
            ),
        )

    payload, bot_ids, dataset_card = normalize_pan19_zip(
        archive_path,
        dataset_id=2019,
    )

    assert payload["id"] == 2019
    assert payload["lang"] == "en"
    assert payload["metadata"]["source_name"] == "pan19-en"
    assert payload["metadata"]["normalization"]["placeholder_timestamps_used"] is True
    assert payload["metadata"]["normalization"]["profile_metadata_missing_in_source"] is True

    users = {user["id"]: user for user in payload["users"]}
    assert set(users) == {"pan19-en:author-a", "pan19-en:author-b"}
    assert users["pan19-en:author-a"]["tweet_count"] == 2
    assert users["pan19-en:author-b"]["tweet_count"] == 1
    assert users["pan19-en:author-a"]["username"] == "author-a"
    assert users["pan19-en:author-a"]["name"] == ""
    assert users["pan19-en:author-a"]["z_score"] == 1.0
    assert users["pan19-en:author-b"]["z_score"] == -1.0

    first_post = payload["posts"][0]
    assert first_post["author_id"] == "pan19-en:author-a"
    assert first_post["id"] == "pan19-en:post:author-a-0"
    assert first_post["created_at"] == "1970-01-01T00:00:00.000Z"

    assert bot_ids == ["pan19-en:author-a"]
    assert dataset_card["record_counts"]["accounts"] == 2
    assert dataset_card["record_counts"]["bots"] == 1
