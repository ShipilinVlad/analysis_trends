from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from youtube_analytics.collector import collect_top_level_comments
from youtube_analytics.errors import (
    AccessError,
    ApiError,
    InvalidRequestError,
    QuotaExceededError,
    StorageError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    StopReason,
)


def thread(comment_id: str, day: int = 11) -> CommentThread:
    timestamp = datetime(2026, 11, day, tzinfo=UTC)
    return CommentThread(
        comment=CommentRecord(
            comment_id=comment_id,
            video_id="video",
            text="Текст",
            published_at=timestamp,
            updated_at=timestamp,
            collected_at=timestamp,
        ),
        total_reply_count=5,
    )


class FakeClient:
    def __init__(self, pages: list[Page[CommentThread] | ApiError]) -> None:
        self.pages = iter(pages)
        self.calls: list[tuple[str, str | None]] = []
        self.before_request: Callable[[], None] | None = None

    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]:
        if self.before_request is not None:
            self.before_request()
        self.calls.append((video_id, page_token))
        page = next(self.pages)
        if isinstance(page, ApiError):
            raise page
        return page


def test_pagination_filters_duplicates_and_limits_unique_matching_parents() -> None:
    client = FakeClient(
        [
            Page(items=(thread("too-new", 13), thread("first")), next_page_token="a"),
            Page(items=(), next_page_token="b"),
            Page(
                items=(
                    thread("first"),
                    thread("too-old", 9),
                    thread("second", 12),
                    thread("third"),
                ),
                next_page_token="c",
            ),
        ]
    )
    saved: list[tuple[CommentThread, ...]] = []
    settings = CollectionSettings(
        max_top_level_comments_per_video=2,
        comment_published_from=datetime(2026, 11, 11, tzinfo=UTC),
        comment_published_to=datetime(2026, 11, 13, tzinfo=UTC),
    )

    result = collect_top_level_comments(client, "video", settings, saved.append)

    assert [[item.comment.comment_id for item in page] for page in saved] == [
        ["first"],
        ["second"],
    ]
    assert client.calls == [("video", None), ("video", "a"), ("video", "b")]
    assert result.operation.collected == 2
    assert result.operation.stop_reason == StopReason.LIMIT_REACHED
    assert result.requests == 3
    assert result.errors == ()


def test_page_is_delivered_before_next_request() -> None:
    saved: list[tuple[CommentThread, ...]] = []
    client = FakeClient(
        [
            Page(items=(thread("first"),), next_page_token="a"),
            Page(items=(thread("second"),)),
        ]
    )

    def before_request() -> None:
        if client.calls:
            assert len(saved) == 1

    client.before_request = before_request
    result = collect_top_level_comments(
        client,
        "video",
        CollectionSettings(max_top_level_comments_per_video=None),
        saved.append,
    )

    assert result.operation.collected == 2
    assert result.operation.stop_reason == StopReason.EXHAUSTED
    assert len(saved) == 2


def test_old_comment_does_not_stop_scan_of_later_pages() -> None:
    client = FakeClient(
        [
            Page(items=(thread("old", 9),), next_page_token="a"),
            Page(items=(thread("matching", 11),)),
        ]
    )
    saved: list[tuple[CommentThread, ...]] = []
    settings = CollectionSettings(
        comment_published_from=datetime(2026, 11, 11, tzinfo=UTC)
    )

    result = collect_top_level_comments(client, "video", settings, saved.append)

    assert result.operation.collected == 1
    assert saved[0][0].comment.comment_id == "matching"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            QuotaExceededError("quota", code=403, reason="quotaExceeded"),
            StopReason.QUOTA_EXCEEDED,
        ),
        (
            VideoUnavailableError("disabled", code=403, reason="commentsDisabled"),
            StopReason.DISABLED,
        ),
        (
            VideoUnavailableError("missing", code=404, reason="videoNotFound"),
            StopReason.UNAVAILABLE,
        ),
        (AccessError("access", code=403, reason="accessDenied"), StopReason.ERROR),
        (ApiError("failure"), StopReason.ERROR),
    ],
)
def test_api_failure_keeps_delivered_pages_and_reports_stop_reason(
    error: ApiError, reason: StopReason
) -> None:
    client = FakeClient([Page(items=(thread("first"),), next_page_token="a"), error])
    saved: list[tuple[CommentThread, ...]] = []

    result = collect_top_level_comments(
        client, "video", CollectionSettings(), saved.append
    )

    assert saved[0][0].comment.comment_id == "first"
    assert result.operation.collected == 1
    assert result.operation.stop_reason == reason
    assert result.requests == 2
    assert result.errors[0].code == error.code
    assert result.errors[0].reason == (error.reason or "apiError")
    assert result.errors[0].video_id == "video"


def test_storage_failure_stops_before_next_request() -> None:
    client = FakeClient([Page(items=(thread("first"),), next_page_token="a")])

    def fail(page: tuple[CommentThread, ...]) -> None:
        raise StorageError("write failure")

    with pytest.raises(StorageError):
        collect_top_level_comments(client, "video", CollectionSettings(), fail)

    assert len(client.calls) == 1


def test_repeated_page_token_stops_without_looping() -> None:
    client = FakeClient([Page(next_page_token="a"), Page(next_page_token="a")])
    saved: list[tuple[CommentThread, ...]] = []

    result = collect_top_level_comments(
        client, "video", CollectionSettings(), saved.append
    )

    assert result.operation.stop_reason == StopReason.ERROR
    assert result.errors[0].reason == "repeatedPageToken"
    assert result.requests == 2
    assert saved == []


def test_empty_video_id_does_not_send_request() -> None:
    client = FakeClient([])

    with pytest.raises(InvalidRequestError):
        collect_top_level_comments(client, " ", CollectionSettings(), lambda page: None)

    assert client.calls == []
