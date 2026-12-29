from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics.collector import collect_replies
from youtube_analytics.errors import (
    AccessError,
    ApiError,
    CommentUnavailableError,
    InvalidRequestError,
    QuotaExceededError,
    StorageError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    InvalidRecord,
    ItemCounts,
    Operation,
    Page,
    StopReason,
)
from youtube_analytics.storage import RunStorage, iter_comments
from youtube_analytics.validation import parse_reply


def reply(identifier: str, day: int = 11, parent_id: str = "parent") -> CommentRecord:
    timestamp = datetime(2026, 11, day, tzinfo=UTC)
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text="  😀\nРеклама https://example.com  ",
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def invalid() -> InvalidRecord:
    record = parse_reply(None, "video", "parent", datetime.now(UTC), 0)
    assert isinstance(record, InvalidRecord)
    return record


class Client:
    def __init__(self, pages: list[Page[CommentRecord] | ApiError]) -> None:
        self.pages = iter(pages)
        self.calls: list[tuple[str, str, str | None]] = []
        self.before_request: Callable[[], None] | None = None

    def fetch_replies(
        self, video_id: str, parent_id: str, page_token: str | None = None
    ) -> Page[CommentRecord]:
        if self.before_request is not None:
            self.before_request()
        self.calls.append((video_id, parent_id, page_token))
        page = next(self.pages)
        if isinstance(page, ApiError):
            raise page
        return page


def test_reply_pagination_uses_own_limit_dates_and_mutually_exclusive_counts() -> None:
    client = Client(
        [
            Page(items=(reply("old", 9), reply("one")), next_page_token="a"),
            Page(invalid_records=(invalid(),), next_page_token="b"),
            Page(
                items=(
                    reply("one"),
                    reply("two", 12),
                    reply("three"),
                    reply("late", 13),
                ),
                next_page_token="unused",
            ),
        ]
    )
    saved = []
    diagnostics = []
    checkpoints = []

    def before_request() -> None:
        if len(client.calls) == 1:
            assert saved[0][0].comment_id == "one"
        elif len(client.calls) == 2:
            assert len(diagnostics) == 1
            assert diagnostics[0][0].page_index == 1
            assert checkpoints[-1].invalid_records == 1

    client.before_request = before_request
    settings = CollectionSettings(
        max_top_level_comments_per_video=1,
        max_replies_per_thread=2,
        comment_published_from=datetime(2026, 11, 11, tzinfo=UTC),
        comment_published_to=datetime(2026, 11, 13, tzinfo=UTC),
    )

    result = collect_replies(
        client,
        "video",
        "parent",
        settings,
        saved.append,
        diagnostics.append,
        checkpoints.append,
    )

    assert [[item.comment_id for item in page] for page in saved] == [["one"], ["two"]]
    assert client.calls == [
        ("video", "parent", None),
        ("video", "parent", "a"),
        ("video", "parent", "b"),
    ]
    assert result.operation.operation == Operation.REPLIES
    assert result.operation.parent_id == "parent"
    assert result.operation.collected == 2
    assert result.operation.stop_reason == StopReason.LIMIT_REACHED
    assert result.requests == 3
    assert result.errors == ()
    assert result.item_counts == ItemCounts(
        received_items=7,
        saved_comments=2,
        invalid_records=1,
        duplicate_ids=1,
        excluded_by_period=2,
        not_processed_due_to_limit=1,
    )


@pytest.mark.parametrize("limit", [1, None])
def test_disabled_replies_ignore_limit_and_make_no_requests(limit: int | None) -> None:
    client = Client([])
    saved = []

    result = collect_replies(
        client,
        "video",
        "parent",
        CollectionSettings(include_replies=False, max_replies_per_thread=limit),
        saved.append,
    )

    assert result.operation.stop_reason == StopReason.SKIPPED
    assert result.operation.parent_id == "parent"
    assert result.requests == 0
    assert result.item_counts == ItemCounts()
    assert client.calls == [] and saved == []


def test_unlimited_replies_follow_empty_page_with_continuation() -> None:
    client = Client(
        [
            Page(next_page_token="a"),
            Page(items=(reply("one"), reply("two")), next_page_token="b"),
            Page(items=(reply("three"),)),
        ]
    )
    saved = []

    result = collect_replies(
        client,
        "video",
        "parent",
        CollectionSettings(
            max_top_level_comments_per_video=1, max_replies_per_thread=None
        ),
        saved.append,
    )

    assert result.operation.stop_reason == StopReason.EXHAUSTED
    assert result.operation.collected == 3 and result.requests == 3
    assert sum(len(page) for page in saved) == 3


def test_reply_limit_is_reset_for_each_parent() -> None:
    client = Client(
        [
            Page(items=(reply("a1", parent_id="a"), reply("a2", parent_id="a"))),
            Page(items=(reply("b1", parent_id="b"), reply("b2", parent_id="b"))),
        ]
    )
    settings = CollectionSettings(max_replies_per_thread=1)
    saved = []

    first = collect_replies(client, "video", "a", settings, saved.append)
    second = collect_replies(client, "video", "b", settings, saved.append)

    assert first.operation.collected == second.operation.collected == 1
    assert first.operation.parent_id == "a" and second.operation.parent_id == "b"
    assert [item.comment_id for page in saved for item in page] == ["a1", "b1"]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            QuotaExceededError("quota", code=403, reason="quotaExceeded"),
            StopReason.QUOTA_EXCEEDED,
        ),
        (
            CommentUnavailableError("missing", code=404, reason="commentNotFound"),
            StopReason.UNAVAILABLE,
        ),
        (AccessError("access", code=403, reason="accessDenied"), StopReason.ERROR),
    ],
)
def test_branch_failure_preserves_pages_and_records_parent_context(
    error: ApiError, reason: StopReason
) -> None:
    client = Client([Page(items=(reply("one"),), next_page_token="a"), error])
    saved = []

    result = collect_replies(
        client, "video", "parent", CollectionSettings(), saved.append
    )

    assert saved[0][0].comment_id == "one"
    assert result.operation.collected == 1 and result.requests == 2
    assert result.operation.stop_reason == reason
    assert result.errors[0].operation == Operation.REPLIES
    assert result.errors[0].parent_id == "parent"
    assert result.errors[0].video_id == "video"
    assert result.errors[0].reason == error.reason


def test_repeated_reply_token_stops_branch_without_loop() -> None:
    client = Client([Page(next_page_token="a"), Page(next_page_token="a")])

    result = collect_replies(
        client, "video", "parent", CollectionSettings(), lambda page: None
    )

    assert result.operation.stop_reason == StopReason.ERROR
    assert result.errors[0].reason == "repeatedPageToken"
    assert result.errors[0].parent_id == "parent"
    assert result.requests == 2


def test_invalid_reply_storage_failure_stops_before_next_request() -> None:
    client = Client(
        [
            Page(items=(reply("one"),), next_page_token="a"),
            Page(invalid_records=(invalid(),), next_page_token="b"),
        ]
    )
    saved = []

    def fail(records: tuple[InvalidRecord, ...]) -> None:
        raise StorageError("invalid journal failure")

    with pytest.raises(StorageError):
        collect_replies(
            client,
            "video",
            "parent",
            CollectionSettings(),
            saved.append,
            on_invalid=fail,
        )

    assert saved[0][0].comment_id == "one"
    assert len(client.calls) == 2


def test_reply_collection_writes_records_and_diagnostics_to_storage(
    tmp_path: Path,
) -> None:
    settings = CollectionSettings(output_dir=tmp_path)
    storage = RunStorage.create(settings)
    client = Client(
        [
            Page(items=(reply("one"),), next_page_token="a"),
            Page(items=(reply("two"),), invalid_records=(invalid(),)),
        ]
    )

    result = collect_replies(
        client,
        "video",
        "parent",
        settings,
        storage.append_comments,
        on_invalid=storage.append_invalid_records,
    )
    storage.export_json()

    assert result.operation.stop_reason == StopReason.EXHAUSTED
    assert result.item_counts.invalid_records == 1
    assert storage.report.counters.top_level_comments == 0
    assert storage.report.counters.replies == 2
    assert storage.report.data_errors
    assert all(
        item.parent_id == "parent" for item in iter_comments(storage.journal_path)
    )
    diagnostic = InvalidRecord.model_validate_json(
        storage.invalid_path.read_text(encoding="utf-8").strip()
    )
    assert diagnostic.operation == Operation.REPLIES
    assert diagnostic.parent_id == "parent" and diagnostic.page_index == 1


@pytest.mark.parametrize(("video_id", "parent_id"), [("", "parent"), ("video", " ")])
def test_missing_context_does_not_request_replies(
    video_id: str, parent_id: str
) -> None:
    client = Client([])
    with pytest.raises(InvalidRequestError):
        collect_replies(
            client, video_id, parent_id, CollectionSettings(), lambda page: None
        )
    assert client.calls == []
