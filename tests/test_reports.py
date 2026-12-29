from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    ErrorRecord,
    Operation,
    OperationReport,
    Page,
    RequestCounts,
    RunCounters,
    RunReport,
    RunStatus,
    SearchQuery,
    StopReason,
)


@pytest.fixture
def parent() -> CommentRecord:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id="parent",
        video_id="video",
        text="Текст",
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def test_thread_page_preserves_reply_count_and_continuation(
    parent: CommentRecord,
) -> None:
    page = Page[CommentThread](
        items=(CommentThread(comment=parent, total_reply_count=125),),
        next_page_token="next-page",
    )

    restored = Page[CommentThread].model_validate_json(page.model_dump_json())

    assert restored == page
    assert len(restored.items) == 1
    assert restored.next_page_token == "next-page"
    assert restored.items[0].total_reply_count == 125
    assert restored.items[0].comment.parent_id is None


def test_empty_page_can_still_have_continuation() -> None:
    page = Page[CommentRecord](next_page_token="next-page")

    assert page.items == ()
    assert page.next_page_token is not None
    assert Page[CommentRecord]().next_page_token is None


def test_reply_cannot_be_used_as_thread_parent(parent: CommentRecord) -> None:
    reply = parent.model_copy(update={"parent_id": "another-parent"})

    with pytest.raises(ValidationError, match="верхнего уровня"):
        CommentThread(comment=reply)


def test_report_preserves_partial_results_and_request_counts() -> None:
    started = datetime(2026, 11, 11, tzinfo=UTC)
    report = RunReport(
        run_id="run-1",
        started_at=started,
        finished_at=started + timedelta(minutes=1),
        status=RunStatus.PARTIAL,
        settings=CollectionSettings(),
        queries=(SearchQuery(query_id="q", language_hint="ru", text="тема"),),
        files={"comments": Path("data/exports/run-1/comments.jsonl")},
        counters=RunCounters(
            videos_found=1,
            videos_processed=1,
            top_level_comments=10,
            replies=3,
            requests=RequestCounts(search=1, top_level_comments=2, replies=5),
        ),
        operations=(
            OperationReport(
                operation=Operation.TOP_LEVEL_COMMENTS,
                video_id="video",
                collected=10,
                stop_reason=StopReason.LIMIT_REACHED,
            ),
            OperationReport(
                operation=Operation.REPLIES,
                video_id="video",
                parent_id="parent",
                collected=3,
                stop_reason=StopReason.QUOTA_EXCEEDED,
            ),
        ),
        errors=(
            ErrorRecord(
                operation=Operation.REPLIES,
                code=403,
                reason="quotaExceeded",
                video_id="video",
                parent_id="parent",
            ),
        ),
    )

    restored = RunReport.model_validate_json(report.model_dump_json())

    assert restored == report
    assert restored.status == RunStatus.PARTIAL
    assert restored.counters.requests.replies == 5
    assert restored.operations[1].collected == 3
    assert restored.errors[0].parent_id == "parent"
    assert "youtube_api_key" not in restored.model_dump_json()


def test_new_report_is_running_with_zero_counts() -> None:
    report = RunReport(
        run_id="run-1",
        started_at=datetime(2026, 11, 11, tzinfo=UTC),
        settings=CollectionSettings(),
    )

    assert report.status == RunStatus.RUNNING
    assert report.finished_at is None
    assert report.counters.top_level_comments == 0
    assert report.counters.replies == 0
    assert report.errors == ()


@pytest.mark.parametrize("status", ["completed", "partial", "failed", "interrupted"])
def test_terminal_status_requires_finish_time(status: str) -> None:
    with pytest.raises(ValidationError, match="время окончания"):
        RunReport.model_validate(
            {
                "run_id": "run-1",
                "started_at": datetime(2026, 11, 11, tzinfo=UTC),
                "status": status,
                "settings": CollectionSettings(),
            }
        )


@pytest.mark.parametrize(
    ("status", "finished"),
    [
        (RunStatus.RUNNING, datetime(2026, 11, 12, tzinfo=UTC)),
        (RunStatus.COMPLETED, datetime(2026, 11, 10, tzinfo=UTC)),
    ],
)
def test_rejects_inconsistent_run_times(status: RunStatus, finished: datetime) -> None:
    with pytest.raises(ValidationError):
        RunReport(
            run_id="run-1",
            started_at=datetime(2026, 11, 11, tzinfo=UTC),
            finished_at=finished,
            status=status,
            settings=CollectionSettings(),
        )


@pytest.mark.parametrize("count", [-1, True, 1.5, "1"])
def test_rejects_invalid_counters(count: object) -> None:
    with pytest.raises(ValidationError):
        RunCounters.model_validate({"replies": count})


@pytest.mark.parametrize(
    "values",
    [
        {"operation": "search"},
        {"operation": "top_level_comments"},
        {"operation": "replies", "video_id": "video"},
        {"operation": "search", "query_id": "q", "stop_reason": "unknown"},
    ],
)
def test_rejects_incomplete_operation_scope(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        OperationReport.model_validate(values)


def test_rejects_raw_error_payload() -> None:
    with pytest.raises(ValidationError):
        ErrorRecord.model_validate(
            {
                "operation": "replies",
                "reason": "quotaExceeded",
                "raw_response": {"key": "test-key"},
            }
        )
