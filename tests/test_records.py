from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from youtube_analytics.models import CommentRecord, SearchHit, SearchQuery, VideoRecord


def test_search_preserves_queries_for_shared_video() -> None:
    queries = [
        SearchQuery(query_id="ru-1", language_hint="ru", text=" электромобили "),
        SearchQuery(query_id="en-1", language_hint="en", text="electric cars"),
    ]
    hits = [
        SearchHit(query_id="ru-1", video_id="shared-video", rank=1),
        SearchHit(query_id="en-1", video_id="shared-video", rank=2),
    ]

    assert queries[0].text == "электромобили"
    assert hits[0].video_id == hits[1].video_id
    assert hits[0].query_id != hits[1].query_id


@pytest.mark.parametrize(
    "values",
    [
        {"query_id": "", "language_hint": "ru", "text": "test"},
        {"query_id": "q", "language_hint": "fr", "text": "test"},
        {"query_id": "q", "language_hint": "en", "text": "   "},
    ],
)
def test_rejects_invalid_search_query(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchQuery.model_validate(values)


@pytest.mark.parametrize("rank", [0, -1, True, 1.5, "1"])
def test_search_rank_must_be_positive_integer(rank: object) -> None:
    with pytest.raises(ValidationError):
        SearchHit.model_validate({"query_id": "q", "video_id": "video", "rank": rank})


@pytest.mark.parametrize("parent_id", [None, "parent-comment"])
def test_comment_json_preserves_text_links_and_utc_dates(parent_id: str | None) -> None:
    timestamp = datetime(2026, 11, 11, 7, tzinfo=timezone(timedelta(hours=7)))
    text = '  Текст 😀\n"цитата", ссылка https://example.com  '
    record = CommentRecord(
        comment_id="comment",
        video_id="video",
        parent_id=parent_id,
        text=text,
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )

    restored = CommentRecord.model_validate_json(record.model_dump_json())

    assert restored == record
    assert restored.text == text
    assert restored.parent_id == parent_id
    assert restored.published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert restored.published_at.tzinfo == UTC
    assert restored.updated_at.tzinfo == UTC
    assert restored.collected_at.tzinfo == UTC
    assert "language_hint" not in restored.model_dump()


@pytest.mark.parametrize("field", ["published_at", "updated_at", "collected_at"])
def test_comment_rejects_dates_without_timezone(field: str) -> None:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    values = {
        "comment_id": "comment",
        "video_id": "video",
        "text": "",
        "published_at": timestamp,
        "updated_at": timestamp,
        "collected_at": timestamp,
        field: timestamp.replace(tzinfo=None),
    }

    with pytest.raises(ValidationError):
        CommentRecord.model_validate(values)


@pytest.mark.parametrize("field", ["comment_id", "video_id", "parent_id"])
def test_comment_rejects_empty_identifiers(field: str) -> None:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    values = {
        "comment_id": "comment",
        "video_id": "video",
        "text": "test",
        "published_at": timestamp,
        "updated_at": timestamp,
        "collected_at": timestamp,
        field: "   ",
    }

    with pytest.raises(ValidationError):
        CommentRecord.model_validate(values)


def test_video_normalizes_timestamp_and_preserves_title() -> None:
    record = VideoRecord(
        video_id="video",
        title="Название видео 😀",
        published_at=datetime(2026, 11, 11, 7, tzinfo=timezone(timedelta(hours=7))),
    )

    restored = VideoRecord.model_validate_json(record.model_dump_json())

    assert restored.title == "Название видео 😀"
    assert restored.published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert restored.published_at.tzinfo == UTC


def test_video_rejects_extra_author_fields() -> None:
    with pytest.raises(ValidationError):
        VideoRecord.model_validate(
            {
                "video_id": "video",
                "title": "title",
                "published_at": datetime(2026, 11, 11, tzinfo=UTC),
                "author_name": "unused",
            }
        )
