import json
from datetime import UTC, datetime

import pytest

from youtube_analytics.errors import (
    AccessError,
    ApiError,
    InvalidRequestError,
    QuotaExceededError,
    StorageError,
    VideoUnavailableError,
)
from youtube_analytics.group_runner import run_video_group
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Operation,
    Page,
    RequestCounts,
    RunReport,
    RunStatus,
    StopReason,
)
from youtube_analytics.storage import RunStorage, iter_comments

FIRST = "e_fYtlqpqjs"
SECOND = "AbC_12-xyZ9"
THIRD = "Z0123456789"


def comment(video_id, parent_id=None):
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=f"reply-{video_id}" if parent_id else f"parent-{video_id}",
        video_id=video_id,
        parent_id=parent_id,
        text="",
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


class Client:
    def __init__(self, output, parents=None, replies=None, attempts=1):
        self.output = output
        self.parents = parents or {}
        self.replies = replies or {}
        self.calls = []
        self.request_counts = RequestCounts()
        self.attempts = attempts

    def fetch_comment_threads(self, video_id, page_token=None):
        report_path = next(self.output.glob("*/report.json"))
        report = RunReport.model_validate_json(report_path.read_text())
        assert report.status == RunStatus.RUNNING
        assert report.requested_video_ids
        assert report.counters.videos_found == len(report.requested_video_ids)
        self.calls.append(("parents", video_id))
        self.request_counts = self.request_counts.model_copy(
            update={
                "top_level_comments": self.request_counts.top_level_comments
                + self.attempts
            }
        )
        result = self.parents.get(
            video_id,
            Page(
                items=(CommentThread(comment=comment(video_id), total_reply_count=1),)
            ),
        )
        if isinstance(result, BaseException):
            raise result
        return result

    def fetch_replies(self, video_id, parent_id, page_token=None):
        self.calls.append(("replies", video_id))
        self.request_counts = self.request_counts.model_copy(
            update={"replies": self.request_counts.replies + 1}
        )
        result = self.replies.get(video_id, Page(items=(comment(video_id, parent_id),)))
        if isinstance(result, BaseException):
            raise result
        return result


def assert_saved(report):
    assert RunReport.model_validate_json(report.files["report"].read_text()) == report
    assert json.loads(report.files["comments"].read_text()) == [
        item.model_dump(mode="json")
        for item in iter_comments(report.files["comments_journal"])
    ]


def test_group_keeps_order_deduplicates_and_ignores_search_limit(tmp_path):
    client = Client(tmp_path, attempts=2)
    progress = []
    report = run_video_group(
        client,
        (SECOND, f"https://youtu.be/{FIRST}", SECOND),
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=1),
        on_progress=progress.append,
    )
    assert report.status == RunStatus.COMPLETED
    assert report.requested_video_ids == (SECOND, FIRST)
    assert report.counters.videos_found == report.counters.videos_processed == 2
    assert report.counters.top_level_comments == report.counters.replies == 2
    assert report.counters.requests == RequestCounts(top_level_comments=4, replies=2)
    assert client.calls == [
        ("parents", SECOND),
        ("replies", SECOND),
        ("parents", FIRST),
        ("replies", FIRST),
    ]
    assert len(list(tmp_path.iterdir())) == 1
    assert all(item.counters.videos_found == 2 for item in progress)
    assert report.queries == report.search_results == ()
    assert_saved(report)


@pytest.mark.parametrize(
    "failure",
    [
        VideoUnavailableError("disabled", reason="commentsDisabled"),
        ApiError("temporary", reason="temporaryError"),
    ],
)
def test_local_video_error_continues_group(tmp_path, failure):
    client = Client(tmp_path, parents={FIRST: failure})
    report = run_video_group(
        client,
        (FIRST, SECOND),
        CollectionSettings(output_dir=tmp_path, include_replies=False),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.top_level_comments == 1
    assert report.counters.videos_processed == 2
    assert client.calls == [("parents", FIRST), ("parents", SECOND)]
    assert report.errors[0].video_id == FIRST
    assert_saved(report)


@pytest.mark.parametrize(
    "failure,stop",
    [
        (
            QuotaExceededError("quota", reason="quotaExceeded"),
            StopReason.QUOTA_EXCEEDED,
        ),
        (AccessError("access", reason="accessDenied"), StopReason.ERROR),
    ],
)
def test_global_parent_failure_stops_remaining_videos(tmp_path, failure, stop):
    client = Client(tmp_path, parents={SECOND: failure})
    report = run_video_group(
        client,
        (FIRST, SECOND, THIRD),
        CollectionSettings(output_dir=tmp_path, include_replies=False),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.videos_found == 3
    assert report.counters.videos_processed == 2
    assert client.calls == [("parents", FIRST), ("parents", SECOND)]
    assert report.operations[-1].video_id == THIRD
    assert report.operations[-1].stop_reason == stop
    assert_saved(report)


def test_reply_quota_stops_group_after_saving_parent(tmp_path):
    client = Client(
        tmp_path, replies={FIRST: QuotaExceededError("quota", reason="quotaExceeded")}
    )
    report = run_video_group(
        client, (FIRST, SECOND), CollectionSettings(output_dir=tmp_path)
    )
    assert report.counters.top_level_comments == 1
    assert client.calls == [("parents", FIRST), ("replies", FIRST)]
    assert report.operations[-1].video_id == SECOND
    assert report.operations[-1].stop_reason == StopReason.QUOTA_EXCEEDED
    assert_saved(report)


def test_interrupt_on_second_video_preserves_data_and_marks_pending_video(tmp_path):
    client = Client(tmp_path, replies={SECOND: KeyboardInterrupt()})
    report = run_video_group(
        client, (FIRST, SECOND, THIRD), CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.top_level_comments == 2
    assert report.counters.replies == 1
    assert report.counters.item_counts.saved_comments == 3
    assert report.counters.videos_processed == 2
    assert report.counters.requests == RequestCounts(top_level_comments=2, replies=2)
    assert report.operations[-1].video_id == THIRD
    assert report.operations[-1].stop_reason == StopReason.INTERRUPTED
    assert not report.errors
    assert_saved(report)


def test_initial_progress_interrupt_makes_no_requests(tmp_path):
    client = Client(tmp_path)
    called = False

    def interrupt(report):
        nonlocal called
        if not called:
            called = True
            raise KeyboardInterrupt

    report = run_video_group(
        client,
        (FIRST, SECOND),
        CollectionSettings(output_dir=tmp_path),
        on_progress=interrupt,
    )
    assert report.status == RunStatus.INTERRUPTED
    assert not client.calls
    assert report.counters.videos_processed == 0
    assert all(op.stop_reason == StopReason.INTERRUPTED for op in report.operations)
    assert_saved(report)


def test_storage_failure_after_second_write_keeps_both_videos(tmp_path, monkeypatch):
    client = Client(tmp_path)
    original = RunStorage.append_comments

    def fail_after_write(self, records):
        original(self, records)
        if records and records[0].video_id == SECOND:
            raise StorageError("failed")

    monkeypatch.setattr(RunStorage, "append_comments", fail_after_write)
    report = run_video_group(
        client,
        (FIRST, SECOND, THIRD),
        CollectionSettings(output_dir=tmp_path, include_replies=False),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.top_level_comments == 2
    assert report.counters.item_counts.saved_comments == 2
    assert report.counters.videos_found == 3
    assert report.counters.videos_processed == 2
    assert client.calls == [("parents", FIRST), ("parents", SECOND)]
    assert report.operations[-1].video_id == THIRD
    assert report.operations[-1].stop_reason == StopReason.ERROR
    assert_saved(report)


@pytest.mark.parametrize(
    "values", [(), (FIRST, "invalid"), (FIRST, f"https://example.com/watch?v={SECOND}")]
)
def test_invalid_group_is_rejected_before_storage_and_requests(tmp_path, values):
    client = Client(tmp_path)
    with pytest.raises(InvalidRequestError):
        run_video_group(client, values, CollectionSettings(output_dir=tmp_path))
    assert not client.calls
    assert not list(tmp_path.iterdir())


def test_export_failure_keeps_interrupted_status(tmp_path, monkeypatch):
    client = Client(tmp_path, parents={FIRST: KeyboardInterrupt()})

    def fail(self):
        raise StorageError("failed")

    monkeypatch.setattr(RunStorage, "export_json", fail)
    report = run_video_group(
        client, (FIRST, SECOND), CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert report.errors[-1].operation == Operation.EXPORT
    assert RunReport.model_validate_json(report.files["report"].read_text()) == report
