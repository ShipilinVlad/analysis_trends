import json
import signal
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from youtube_analytics import storage as storage_module
from youtube_analytics import youtube_client
from youtube_analytics.errors import StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    InvalidRecord,
    Page,
    RunReport,
)
from youtube_analytics.runner import run_video_collection
from youtube_analytics.storage import RunStorage, iter_comments
from youtube_analytics.transport import SingleAttemptHttp
from youtube_analytics.validation import parse_comment_thread
from youtube_analytics.youtube_client import YouTubeClient


def comment(identifier: str, parent_id: str | None = None) -> CommentRecord:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text="  😀\nТекст  ",
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def parent(identifier: str = "p1", replies: int = 0) -> CommentThread:
    return CommentThread(comment=comment(identifier), total_reply_count=replies)


class Client:
    def __init__(self, pages: list, replies: list | None = None) -> None:
        self.pages = iter(pages)
        self.replies = iter(replies or [])
        self.calls = []

    def fetch_comment_threads(self, video_id, page_token=None):
        self.calls.append(("parents", page_token))
        page = next(self.pages)
        if isinstance(page, BaseException):
            raise page
        return page

    def fetch_replies(self, video_id, parent_id, page_token=None):
        self.calls.append((parent_id, page_token))
        page = next(self.replies)
        if isinstance(page, BaseException):
            raise page
        return page


def check_report(report: RunReport, parents: int, replies: int = 0) -> None:
    saved = RunReport.model_validate_json(
        report.files["report"].read_text(encoding="utf-8")
    )
    assert saved == report
    assert report.status == "interrupted" and report.finished_at is not None
    assert (
        report.counters.top_level_comments == parents
        and report.counters.replies == replies
    )
    if "comments" in report.files:
        rows = [
            CommentRecord.model_validate(item)
            for item in json.loads(report.files["comments"].read_text(encoding="utf-8"))
        ]
        assert rows == list(iter_comments(report.files["comments_journal"]))
        assert len(rows) == parents + replies
    assert not list(report.files["report"].parent.glob("*.tmp"))


def test_interrupt_before_first_response_exports_empty_result(tmp_path: Path) -> None:
    client = Client([KeyboardInterrupt()])

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report, 0)
    assert report.operations[0].stop_reason == "interrupted"
    assert report.counters.requests.top_level_comments == 1
    assert report.errors == ()


def test_interrupt_parent_pagination_preserves_saved_page(tmp_path: Path) -> None:
    client = Client([Page(items=(parent(),), next_page_token="a"), KeyboardInterrupt()])

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path, include_replies=False)
    )

    check_report(report, 1)
    assert client.calls == [("parents", None), ("parents", "a")]
    assert report.operations[0].stop_reason == "interrupted"
    assert report.operations[0].collected == 1
    assert report.errors == ()


def test_interrupt_reply_pagination_marks_pending_branches_and_preserves_data(
    tmp_path: Path,
) -> None:
    client = Client(
        [Page(items=(parent("p1", 2), parent("p2", 1)), next_page_token="unused")],
        [
            Page(items=(comment("r1", "p1"),), next_page_token="a"),
            KeyboardInterrupt(),
        ],
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report, 2, 1)
    assert client.calls == [("parents", None), ("p1", None), ("p1", "a")]
    assert [operation.stop_reason for operation in report.operations] == [
        "interrupted"
    ] * 3
    assert [operation.collected for operation in report.operations] == [2, 1, 0]
    assert report.counters.requests.replies == 2
    assert report.errors == ()


def test_interrupt_preserves_invalid_records_and_data_errors(tmp_path: Path) -> None:
    invalid = parse_comment_thread(None, "video", datetime.now(UTC), 0)
    assert isinstance(invalid, InvalidRecord)
    client = Client(
        [Page(invalid_records=(invalid,), next_page_token="a"), KeyboardInterrupt()]
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report, 0)
    assert report.data_errors and report.counters.item_counts.invalid_records == 1
    records = report.files["invalid_records"].read_text(encoding="utf-8").splitlines()
    assert len(records) == 1
    assert InvalidRecord.model_validate_json(records[0]).page_index == 0


@pytest.mark.parametrize("scope", ["parents", "replies"])
def test_interrupt_during_retry_delay_stops_next_attempt(
    monkeypatch, tmp_path: Path, scope: str
) -> None:
    service = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=service))
    monkeypatch.setattr(
        youtube_client, "sleep", MagicMock(side_effect=KeyboardInterrupt())
    )
    monkeypatch.setattr(youtube_client, "uniform", MagicMock(return_value=0))
    parent_request = service.commentThreads.return_value.list.return_value
    reply_request = service.comments.return_value.list.return_value
    if scope == "parents":
        parent_request.execute.side_effect = TimeoutError("secret-test-key")
    else:
        parent_request.execute.return_value = {
            "items": [
                {
                    "snippet": {
                        "videoId": "video",
                        "totalReplyCount": 1,
                        "topLevelComment": {
                            "id": "p1",
                            "snippet": {
                                "textDisplay": "",
                                "publishedAt": "2026-11-11T00:00:00Z",
                                "updatedAt": "2026-11-11T00:00:00Z",
                            },
                        },
                    }
                }
            ]
        }
        reply_request.execute.side_effect = TimeoutError("secret-test-key")

    with YouTubeClient(SecretStr("secret-test-key")) as client:
        report = run_video_collection(
            client, "video", CollectionSettings(output_dir=tmp_path)
        )

    check_report(report, int(scope == "replies"))
    parent_request.execute.assert_called_once_with(num_retries=0)
    assert reply_request.execute.call_count == int(scope == "replies")
    assert report.counters.requests.top_level_comments == 1
    assert report.counters.requests.replies == int(scope == "replies")
    assert report.errors == ()
    assert "secret-test-key" not in report.model_dump_json()


@pytest.mark.parametrize("journal", ["comments.jsonl", "invalid_records.jsonl"])
def test_sigint_during_journal_write_finishes_record_and_checkpoint(
    monkeypatch, tmp_path: Path, journal: str
) -> None:
    previous = signal.getsignal(signal.SIGINT)
    original = RunStorage._append_jsonl
    sent = False

    def append(self, path, payload):
        nonlocal sent
        original(self, path, payload)
        if not sent and path.name == journal:
            sent = True
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(RunStorage, "_append_jsonl", append)
    if journal == "comments.jsonl":
        page = Page(items=(parent("p1", 2),), next_page_token="unused")
    else:
        invalid = parse_comment_thread(None, "video", datetime.now(UTC), 0)
        page = Page(invalid_records=(invalid,), next_page_token="unused")
    client = Client([page])

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report, int(journal == "comments.jsonl"))
    assert sent and signal.getsignal(signal.SIGINT) == previous
    assert client.calls == [("parents", None)]
    path = report.files[
        "comments_journal" if journal == "comments.jsonl" else "invalid_records"
    ]
    assert path.read_bytes().endswith(b"\n")
    assert report.counters.item_counts.received_items == 1
    if journal == "comments.jsonl":
        assert report.operations[1].parent_id == "p1"
        assert report.operations[1].stop_reason == "interrupted"
    else:
        assert report.data_errors


def test_sigint_during_initial_report_creates_interrupted_run_without_requests(
    monkeypatch, tmp_path: Path
) -> None:
    original = storage_module.os.fsync
    sent = False

    def fsync(fd):
        nonlocal sent
        original(fd)
        if not sent:
            sent = True
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(storage_module.os, "fsync", fsync)
    client = Client([])

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report, 0)
    assert client.calls == []
    assert report.counters.requests.top_level_comments == 0


def test_sigint_during_export_finishes_export_once_and_marks_interrupted(
    monkeypatch, tmp_path: Path
) -> None:
    original_iter = storage_module.iter_comments
    original_export = RunStorage.export_json
    sent = False
    exports = 0

    def rows(path):
        nonlocal sent
        for row in original_iter(path):
            yield row
            if not sent:
                sent = True
                signal.raise_signal(signal.SIGINT)

    def export(self):
        nonlocal exports
        exports += 1
        return original_export(self)

    monkeypatch.setattr(storage_module, "iter_comments", rows)
    monkeypatch.setattr(RunStorage, "export_json", export)

    report = run_video_collection(
        Client([Page(items=(parent(),))]),
        "video",
        CollectionSettings(output_dir=tmp_path, include_replies=False),
    )

    check_report(report, 1)
    assert exports == 1 and sent
    assert report.operations[0].stop_reason == "exhausted"


def test_export_failure_after_interrupt_preserves_journal_and_status(
    monkeypatch, tmp_path: Path
) -> None:
    def fail(self):
        raise StorageError("export failure")

    monkeypatch.setattr(RunStorage, "export_json", fail)

    report = run_video_collection(
        Client([Page(items=(parent(),), next_page_token="a"), KeyboardInterrupt()]),
        "video",
        CollectionSettings(output_dir=tmp_path, include_replies=False),
    )

    check_report(report, 1)
    assert "comments" not in report.files
    assert len(list(iter_comments(report.files["comments_journal"]))) == 1
    assert report.errors[0].reason == "exportFailed"


def test_failed_interrupted_report_still_attempts_export(
    monkeypatch, tmp_path: Path
) -> None:
    original = RunStorage.write_report

    def write(self, report):
        if report.status == "interrupted":
            raise StorageError("report write failure")
        return original(self, report)

    monkeypatch.setattr(RunStorage, "write_report", write)
    client = Client([Page(items=(parent(),), next_page_token="a"), KeyboardInterrupt()])

    with pytest.raises(StorageError, match="report write failure"):
        run_video_collection(
            client,
            "video",
            CollectionSettings(output_dir=tmp_path, include_replies=False),
        )

    path = next(tmp_path.glob("*/comments.json"))
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
    assert len(list(iter_comments(path.with_suffix(".jsonl")))) == 1


def test_transport_closes_connection_when_interrupted() -> None:
    connection = MagicMock()
    connection.sock = object()
    connection.getresponse.side_effect = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        SingleAttemptHttp()._conn_request(connection, "/", "GET", None, {})

    connection.request.assert_called_once()
    connection.close.assert_called_once()


def test_deferred_signal_does_not_hide_write_failure() -> None:
    previous = signal.getsignal(signal.SIGINT)

    with pytest.raises(StorageError), defer_interrupt():
        signal.raise_signal(signal.SIGINT)
        raise StorageError("write failure")

    assert signal.getsignal(signal.SIGINT) == previous
