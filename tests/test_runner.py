import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics.errors import (
    ApiError,
    QuotaExceededError,
    StorageError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Operation,
    Page,
    RunReport,
    RunStatus,
    StopReason,
)
from youtube_analytics.runner import run_video_collection
from youtube_analytics.storage import RunStorage, iter_comments


def thread(comment_id: str) -> CommentThread:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentThread(
        comment=CommentRecord(
            comment_id=comment_id,
            video_id="video",
            text="Комментарий 😀",
            published_at=timestamp,
            updated_at=timestamp,
            collected_at=timestamp,
        )
    )


class Client:
    def __init__(
        self, output_dir: Path, pages: list[Page[CommentThread] | ApiError]
    ) -> None:
        self.output_dir = output_dir
        self.pages = iter(pages)
        self.calls = 0

    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]:
        self.calls += 1
        paths = list(self.output_dir.glob("*/report.json"))
        assert len(paths) == 1
        report = RunReport.model_validate_json(paths[0].read_text(encoding="utf-8"))
        assert report.status == RunStatus.RUNNING
        assert report.operations[0].video_id == video_id
        page = next(self.pages)
        if isinstance(page, ApiError):
            raise page
        return page


def settings(tmp_path: Path, **updates) -> CollectionSettings:
    return CollectionSettings(output_dir=tmp_path, include_replies=False, **updates)


def assert_saved_report(report: RunReport) -> None:
    saved = RunReport.model_validate_json(
        report.files["report"].read_text(encoding="utf-8")
    )
    assert saved == report
    assert report.finished_at is not None
    assert report.finished_at >= report.started_at


@pytest.mark.parametrize("limit", [None, 1])
def test_successful_run_collects_exports_and_finishes_report(
    tmp_path: Path, limit: int | None
) -> None:
    client = Client(
        tmp_path,
        [
            Page(items=(thread("first"),), next_page_token="next"),
            Page(items=(thread("second"),)),
        ],
    )
    config = settings(tmp_path, max_top_level_comments_per_video=limit)

    report = run_video_collection(client, "video", config)

    assert_saved_report(report)
    assert report.status == RunStatus.COMPLETED
    assert report.settings == config
    assert report.counters.top_level_comments == (2 if limit is None else 1)
    assert report.counters.requests.top_level_comments == client.calls
    assert report.counters.videos_found == 1
    assert report.counters.videos_processed == 1
    assert report.operations[0].stop_reason == (
        StopReason.EXHAUSTED if limit is None else StopReason.LIMIT_REACHED
    )
    exported = json.loads(report.files["comments"].read_text(encoding="utf-8"))
    assert len(exported) == report.counters.top_level_comments
    assert report.errors == ()


def test_quota_failure_exports_partial_data(tmp_path: Path) -> None:
    client = Client(
        tmp_path,
        [
            Page(items=(thread("first"),), next_page_token="next"),
            QuotaExceededError("quota", code=403, reason="quotaExceeded"),
        ],
    )

    report = run_video_collection(client, "video", settings(tmp_path))

    assert_saved_report(report)
    assert report.status == RunStatus.PARTIAL
    assert report.counters.top_level_comments == 1
    assert report.counters.requests.top_level_comments == 2
    assert report.operations[0].stop_reason == StopReason.QUOTA_EXCEEDED
    assert report.errors[0].reason == "quotaExceeded"
    assert len(json.loads(report.files["comments"].read_text(encoding="utf-8"))) == 1


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            VideoUnavailableError("disabled", code=403, reason="commentsDisabled"),
            StopReason.DISABLED,
        ),
        (
            VideoUnavailableError("missing", code=404, reason="videoNotFound"),
            StopReason.UNAVAILABLE,
        ),
    ],
)
def test_unavailable_video_has_failed_report_and_empty_export(
    tmp_path: Path, error: ApiError, reason: StopReason
) -> None:
    report = run_video_collection(
        Client(tmp_path, [error]), "video", settings(tmp_path)
    )

    assert_saved_report(report)
    assert report.status == RunStatus.FAILED
    assert report.operations[0].stop_reason == reason
    assert report.counters.top_level_comments == 0
    assert report.counters.requests.top_level_comments == 1
    assert json.loads(report.files["comments"].read_text(encoding="utf-8")) == []


def test_export_failure_preserves_journal_and_finishes_partial_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(self: RunStorage) -> Path:
        raise StorageError("export failed")

    monkeypatch.setattr(RunStorage, "export_json", fail)

    report = run_video_collection(
        Client(tmp_path, [Page(items=(thread("first"),))]), "video", settings(tmp_path)
    )

    assert_saved_report(report)
    assert report.status == RunStatus.PARTIAL
    assert len(list(iter_comments(report.files["comments_journal"]))) == 1
    assert report.errors[0].operation == Operation.EXPORT
    assert report.errors[0].reason == "exportFailed"
    assert "comments" not in report.files


def test_journal_failure_stops_network_and_reports_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(self: RunStorage, comments) -> None:
        raise StorageError("write failed")

    monkeypatch.setattr(RunStorage, "append_comments", fail)
    client = Client(tmp_path, [Page(items=(thread("first"),), next_page_token="next")])

    report = run_video_collection(client, "video", settings(tmp_path))

    assert_saved_report(report)
    assert client.calls == 1
    assert report.status == RunStatus.FAILED
    assert report.counters.requests.top_level_comments == 1
    assert report.errors[0].operation == Operation.STORAGE
    assert "comments" not in report.files


def test_csv_run_creates_export(tmp_path: Path) -> None:
    config = CollectionSettings(
        output_dir=tmp_path, include_replies=False, export_format="csv"
    )
    client = Client(tmp_path, [Page(items=(thread("parent"),))])
    report = run_video_collection(client, "video", config)
    assert report.status == RunStatus.COMPLETED
    assert report.files["comments"].name == "comments.csv"
    assert report.counters.top_level_comments == 1
    assert_saved_report(report)
