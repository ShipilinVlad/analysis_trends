import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics.errors import (
    AccessError,
    ApiError,
    CommentUnavailableError,
    QuotaExceededError,
    StorageError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    InvalidRecord,
    ItemCounts,
    Page,
    RunReport,
)
from youtube_analytics.runner import run_video_collection
from youtube_analytics.storage import RunStorage, iter_comments
from youtube_analytics.validation import parse_reply


def comment(
    identifier: str, parent_id: str | None = None, day: int = 11, text: str = ""
) -> CommentRecord:
    timestamp = datetime(2026, 11, day, tzinfo=UTC)
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text=text,
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def thread(identifier: str, replies: int = 1, day: int = 11) -> CommentThread:
    return CommentThread(
        comment=comment(identifier, day=day), total_reply_count=replies
    )


class Client:
    def __init__(self, output_dir: Path, parents: dict, replies: dict) -> None:
        self.output_dir = output_dir
        self.parents = parents
        self.replies = replies
        self.calls = []

    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]:
        self.calls.append(("parents", page_token))
        value = self.parents[page_token]
        if isinstance(value, ApiError):
            raise value
        return value

    def fetch_replies(
        self, video_id: str, parent_id: str, page_token: str | None = None
    ) -> Page[CommentRecord]:
        self.calls.append((parent_id, page_token))
        path = next(self.output_dir.glob("*/report.json"))
        report = RunReport.model_validate_json(path.read_text(encoding="utf-8"))
        saved = list(iter_comments(report.files["comments_journal"]))
        assert parent_id in {
            record.comment_id for record in saved if record.parent_id is None
        }
        assert report.status == "running"
        assert (
            report.counters.item_counts.saved_comments
            == report.counters.top_level_comments + report.counters.replies
        )
        assert any(operation.parent_id == parent_id for operation in report.operations)
        value = self.replies[parent_id, page_token]
        if isinstance(value, ApiError):
            raise value
        return value


def check_report(report: RunReport) -> None:
    assert (
        RunReport.model_validate_json(
            report.files["report"].read_text(encoding="utf-8")
        )
        == report
    )
    assert report.finished_at is not None
    assert report.replies_scope == "selected_parents"
    if "comments" in report.files:
        exported = [
            CommentRecord.model_validate(item)
            for item in json.loads(report.files["comments"].read_text(encoding="utf-8"))
        ]
        assert exported == list(iter_comments(report.files["comments_journal"]))
        assert len({record.comment_id for record in exported}) == len(exported)


def test_selected_parents_have_independent_reply_limits_and_combined_counts(
    tmp_path: Path,
) -> None:
    client = Client(
        tmp_path,
        {
            None: Page(
                items=(
                    thread("p1", 2),
                    thread("old", 9, 9),
                    thread("p2"),
                    thread("overflow"),
                ),
                next_page_token="unused",
            )
        },
        {
            ("p1", None): Page(
                items=(
                    comment("r1", "p1"),
                    comment("r1", "p1", text="duplicate"),
                    comment("old-reply", "p1", 9),
                    comment("extra", "p1"),
                )
            ),
            ("p2", None): Page(items=(comment("r2", "p2", text="   "),)),
        },
    )
    settings = CollectionSettings(
        output_dir=tmp_path,
        max_top_level_comments_per_video=2,
        max_replies_per_thread=1,
        comment_published_from=datetime(2026, 11, 11, tzinfo=UTC),
        comment_published_to=datetime(2026, 11, 13, tzinfo=UTC),
    )

    report = run_video_collection(client, "video", settings)

    check_report(report)
    assert report.status == "completed" and report.settings.include_replies
    assert client.calls == [("parents", None), ("p1", None), ("p2", None)]
    assert report.counters.top_level_comments == report.counters.replies == 2
    assert report.counters.requests.top_level_comments == 1
    assert report.counters.requests.replies == 2
    assert report.counters.item_counts == ItemCounts(
        received_items=9,
        saved_comments=4,
        duplicate_ids=1,
        excluded_by_period=2,
        not_processed_due_to_limit=2,
    )
    assert [operation.stop_reason for operation in report.operations] == [
        "limit_reached",
        "limit_reached",
        "limit_reached",
    ]
    assert [operation.collected for operation in report.operations] == [2, 1, 1]


def test_parent_and_reply_pagination_do_not_overwrite_aggregate_counts(
    tmp_path: Path,
) -> None:
    client = Client(
        tmp_path,
        {
            None: Page(items=(thread("p1", 2),), next_page_token="a"),
            "a": Page(items=(thread("p2"),)),
        },
        {
            ("p1", None): Page(items=(comment("r1", "p1"),), next_page_token="x"),
            ("p1", "x"): Page(items=(comment("r1", "p1"), comment("r2", "p1"))),
            ("p2", None): Page(items=(comment("r3", "p2"),)),
        },
    )

    report = run_video_collection(
        client,
        "video",
        CollectionSettings(output_dir=tmp_path, max_replies_per_thread=None),
    )

    check_report(report)
    assert report.status == "completed"
    assert report.counters.top_level_comments == 2 and report.counters.replies == 3
    assert report.counters.item_counts.received_items == 6
    assert report.counters.item_counts.saved_comments == 5
    assert report.counters.item_counts.duplicate_ids == 1
    assert (
        report.counters.requests.top_level_comments == 2
        and report.counters.requests.replies == 3
    )
    assert client.calls == [
        ("parents", None),
        ("p1", None),
        ("p1", "x"),
        ("parents", "a"),
        ("p2", None),
    ]


@pytest.mark.parametrize("include_replies", [False, True])
def test_disabled_or_zero_reply_branches_make_no_reply_requests(
    tmp_path: Path, include_replies: bool
) -> None:
    client = Client(
        tmp_path, {None: Page(items=(thread("p1", 0 if include_replies else 10),))}, {}
    )

    report = run_video_collection(
        client,
        "video",
        CollectionSettings(output_dir=tmp_path, include_replies=include_replies),
    )

    check_report(report)
    assert report.status == "completed"
    assert report.counters.requests.replies == 0 and report.counters.replies == 0
    assert client.calls == [("parents", None)]
    assert report.operations[1].stop_reason == (
        "exhausted" if include_replies else "skipped"
    )


def test_unavailable_branch_does_not_stop_other_parents_or_remove_data(
    tmp_path: Path,
) -> None:
    client = Client(
        tmp_path,
        {None: Page(items=(thread("p1"), thread("p2")))},
        {
            ("p1", None): CommentUnavailableError(
                "missing", code=404, reason="commentNotFound"
            ),
            ("p2", None): Page(items=(comment("r2", "p2"),)),
        },
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report)
    assert report.status == "partial" and not report.data_errors
    assert report.counters.top_level_comments == 2 and report.counters.replies == 1
    assert report.operations[0].stop_reason == "exhausted"
    assert report.operations[1].stop_reason == "unavailable"
    assert report.operations[2].stop_reason == "exhausted"
    assert report.errors[0].parent_id == "p1"


@pytest.mark.parametrize(
    ("error", "limit", "parent_reason"),
    [
        (
            QuotaExceededError("quota", code=403, reason="quotaExceeded"),
            None,
            "quota_exceeded",
        ),
        (
            QuotaExceededError("quota", code=403, reason="quotaExceeded"),
            2,
            "limit_reached",
        ),
        (AccessError("access", code=403, reason="accessDenied"), None, "error"),
    ],
)
def test_global_failure_stops_new_requests_without_phantom_request_counts(
    tmp_path: Path, error: ApiError, limit: int | None, parent_reason: str
) -> None:
    client = Client(
        tmp_path,
        {None: Page(items=(thread("p1"), thread("p2")), next_page_token="unused")},
        {("p1", None): error},
    )

    report = run_video_collection(
        client,
        "video",
        CollectionSettings(output_dir=tmp_path, max_top_level_comments_per_video=limit),
    )

    check_report(report)
    assert report.status == "partial"
    assert report.operations[0].stop_reason == parent_reason
    assert (
        report.counters.requests.top_level_comments == 1
        and report.counters.requests.replies == 1
    )
    assert client.calls == [("parents", None), ("p1", None)]
    assert report.operations[2].stop_reason in ("quota_exceeded", "error")
    assert report.counters.top_level_comments == 2
    assert len(report.errors) == 1 and report.errors[0].parent_id == "p1"


def test_invalid_replies_are_diagnosed_and_keep_parent_and_branch_completion(
    tmp_path: Path,
) -> None:
    invalid = parse_reply(None, "video", "p1", datetime.now(UTC), 0)
    assert isinstance(invalid, InvalidRecord)
    client = Client(
        tmp_path,
        {None: Page(items=(thread("p1", 2),))},
        {
            ("p1", None): Page(
                items=(comment("r1", "p1"),),
                invalid_records=(invalid,),
                next_page_token="a",
            ),
            ("p1", "a"): Page(items=(comment("r2", "p1"),)),
        },
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report)
    assert report.status == "partial" and report.data_errors
    assert report.errors == ()
    assert all(operation.stop_reason == "exhausted" for operation in report.operations)
    assert report.counters.item_counts == ItemCounts(
        received_items=4, saved_comments=3, invalid_records=1
    )
    records = [
        InvalidRecord.model_validate_json(line)
        for line in report.files["invalid_records"]
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 1 and records[0].parent_id == "p1"


def test_duplicate_ids_are_excluded_across_branches(tmp_path: Path) -> None:
    client = Client(
        tmp_path,
        {None: Page(items=(thread("p1"), thread("p2")))},
        {
            ("p1", None): Page(items=(comment("same", "p1"),)),
            ("p2", None): Page(items=(comment("same", "p2"),)),
        },
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report)
    assert report.counters.replies == 1
    assert report.counters.item_counts.duplicate_ids == 1
    assert report.operations[2].collected == 0


def test_reply_write_failure_stops_requests_and_reports_parent_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = RunStorage.append_comments

    def append(self, records):
        if records and records[0].parent_id is not None:
            raise StorageError("reply write failure")
        return original(self, records)

    monkeypatch.setattr(RunStorage, "append_comments", append)
    client = Client(
        tmp_path,
        {None: Page(items=(thread("p1"),), next_page_token="unused")},
        {("p1", None): Page(items=(comment("r1", "p1"),), next_page_token="unused")},
    )

    report = run_video_collection(
        client, "video", CollectionSettings(output_dir=tmp_path)
    )

    check_report(report)
    assert report.status == "partial"
    assert client.calls == [("parents", None), ("p1", None)]
    assert (
        report.errors[0].parent_id == "p1"
        and report.errors[0].reason == "storageFailed"
    )
    assert report.counters.top_level_comments == 1 and report.counters.replies == 0
    assert "comments" not in report.files
