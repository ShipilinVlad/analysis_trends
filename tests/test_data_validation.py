import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import httplib2
import pytest
from googleapiclient.errors import HttpError
from pydantic import SecretStr, ValidationError

from youtube_analytics import youtube_client
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    CollectionSettings,
    InvalidRecord,
    ItemCounts,
    RunReport,
)
from youtube_analytics.runner import run_video_collection
from youtube_analytics.storage import RunStorage, iter_comments
from youtube_analytics.validation import parse_comment_thread
from youtube_analytics.youtube_client import YouTubeClient


def raw_comment(
    identifier: str = "comment", text: object = "Текст", day: int = 11
) -> dict:
    timestamp = f"2026-11-{day:02d}T00:00:00Z"
    return {
        "id": "thread-id",
        "snippet": {
            "videoId": "video",
            "totalReplyCount": 0,
            "topLevelComment": {
                "id": identifier,
                "snippet": {
                    "textDisplay": text,
                    "publishedAt": timestamp,
                    "updatedAt": timestamp,
                },
            },
        },
    }


def run_pages(monkeypatch, tmp_path, pages, **updates):
    service = MagicMock()
    service.commentThreads.return_value.list.return_value.execute.side_effect = pages
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=service))
    settings = CollectionSettings(output_dir=tmp_path, include_replies=False, **updates)
    with YouTubeClient(SecretStr("secret-test-key")) as client:
        report = run_video_collection(client, "video", settings)
    return report, service


def invalid_records(report: RunReport) -> list[InvalidRecord]:
    return [
        InvalidRecord.model_validate_json(line)
        for line in report.files["invalid_records"]
        .read_text(encoding="utf-8")
        .splitlines()
    ]


@pytest.mark.parametrize(
    "text",
    ["", "   ", "😀", "ok", "Реклама https://example.com", '  Текст\n"цитата"\t  '],
)
def test_content_is_preserved_exactly(monkeypatch, tmp_path: Path, text: str) -> None:
    report, _ = run_pages(
        monkeypatch,
        tmp_path,
        [{"items": [raw_comment("first", text), raw_comment("second", text)]}],
    )

    records = list(iter_comments(report.files["comments_journal"]))
    exported = json.loads(report.files["comments"].read_text(encoding="utf-8"))
    assert [record.text for record in records] == [text, text]
    assert [record["text"] for record in exported] == [text, text]
    assert report.status == "completed"
    assert report.counters.item_counts.saved_comments == 2
    assert report.counters.item_counts.duplicate_ids == 0
    assert not report.data_errors
    assert invalid_records(report) == []


def test_mixed_page_counts_each_element_once_even_after_limit(
    monkeypatch, tmp_path: Path
) -> None:
    missing_text = raw_comment("bad-one")
    del missing_text["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
    missing_fields = raw_comment("bad-two")
    del missing_fields["snippet"]["topLevelComment"]["id"]
    missing_fields["snippet"]["topLevelComment"]["snippet"]["publishedAt"] = (
        "wrong-date"
    )
    missing_fields["snippet"]["totalReplyCount"] = -1
    page = {
        "nextPageToken": "unused",
        "items": [
            raw_comment("a", ""),
            missing_text,
            raw_comment("a", "повтор"),
            raw_comment("old", day=9),
            raw_comment("b", ""),
            raw_comment("late", "   "),
            raw_comment("late", "другой текст"),
            missing_fields,
            raw_comment("outside", day=13),
            raw_comment("ad", "Реклама"),
        ],
    }

    report, service = run_pages(
        monkeypatch,
        tmp_path,
        [page],
        max_top_level_comments_per_video=2,
        comment_published_from=datetime(2026, 11, 11, tzinfo=UTC),
        comment_published_to=datetime(2026, 11, 13, tzinfo=UTC),
    )

    assert report.counters.item_counts == ItemCounts(
        received_items=10,
        saved_comments=2,
        invalid_records=2,
        duplicate_ids=2,
        excluded_by_period=2,
        not_processed_due_to_limit=2,
    )
    assert report.counters.top_level_comments == 2
    assert report.status == "partial"
    assert report.data_errors is True
    assert report.operations[0].stop_reason == "limit_reached"
    assert report.errors == ()
    assert report.schema_version == 2
    assert report.settings.schema_version == 1
    records = invalid_records(report)
    assert [record.item_index for record in records] == [1, 7]
    assert [record.page_index for record in records] == [0, 0]
    assert "textDisplay" not in records[0].fields
    assert "comment_id" not in records[1].fields
    assert records[1].fields["publishedAt"] == "wrong-date"
    assert len(records[1].issues) >= 3
    assert [
        record.text for record in iter_comments(report.files["comments_journal"])
    ] == ["", ""]
    service.commentThreads.return_value.list.return_value.execute.assert_called_once()


def test_all_invalid_page_is_saved_before_fetching_next_page(
    monkeypatch, tmp_path: Path
) -> None:
    responses = iter(
        [
            {"items": [None, {"snippet": {}}], "nextPageToken": "next"},
            {"items": [raw_comment("valid", "")]},
        ]
    )
    calls = 0

    def execute(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            paths = list(tmp_path.glob("*/invalid_records.jsonl"))
            assert len(paths) == 1
            assert len(paths[0].read_text(encoding="utf-8").splitlines()) == 2
            report = RunReport.model_validate_json(
                (paths[0].parent / "report.json").read_text(encoding="utf-8")
            )
            assert report.data_errors
            assert report.counters.item_counts.invalid_records == 2
        return next(responses)

    report, _ = run_pages(monkeypatch, tmp_path, execute)

    assert report.status == "partial"
    assert report.operations[0].stop_reason == "exhausted"
    assert report.counters.item_counts.received_items == 3
    assert report.counters.item_counts.saved_comments == 1
    assert report.counters.item_counts.invalid_records == 2
    assert report.counters.requests.top_level_comments == 2
    assert [record.item_index for record in invalid_records(report)] == [0, 1]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("comment_id", " id-with-spaces "),
        ("comment_id", 123),
        ("video_id", None),
        ("video_id", "other-video"),
        ("textDisplay", None),
        ("textDisplay", 1),
        ("textDisplay", {"nested": "unsafe"}),
        ("publishedAt", "not-a-date"),
        ("publishedAt", 12345),
        ("publishedAt", "2026-11-11T00:00:00"),
        ("updatedAt", False),
        ("totalReplyCount", -1),
        ("totalReplyCount", "0"),
        ("totalReplyCount", True),
        ("totalReplyCount", None),
        ("parent_id", "unexpected-parent"),
    ],
)
def test_bad_fields_are_diagnosed_without_substitution(
    field: str, value: object
) -> None:
    raw = raw_comment()
    snippet = raw["snippet"]
    top = snippet["topLevelComment"]
    source = top["snippet"]
    if field == "comment_id":
        top["id"] = value
    elif field == "video_id":
        snippet["videoId"] = value
    elif field == "totalReplyCount":
        snippet[field] = value
    else:
        source["parentId" if field == "parent_id" else field] = value

    parsed = parse_comment_thread(raw, "video", datetime.now(UTC), 3)

    assert isinstance(parsed, InvalidRecord)
    assert parsed.item_index == 3
    assert any(issue.field == field for issue in parsed.issues)
    if isinstance(value, dict):
        assert field not in parsed.fields
    else:
        assert parsed.fields[field] == value


@pytest.mark.parametrize(
    "field",
    [
        "comment_id",
        "video_id",
        "textDisplay",
        "publishedAt",
        "updatedAt",
        "totalReplyCount",
    ],
)
def test_missing_required_fields_are_not_filled(field: str) -> None:
    raw = raw_comment()
    snippet = raw["snippet"]
    top = snippet["topLevelComment"]
    if field == "comment_id":
        del top["id"]
    elif field == "video_id":
        del snippet["videoId"]
    elif field == "totalReplyCount":
        del snippet[field]
    else:
        del top["snippet"][field]

    parsed = parse_comment_thread(raw, "video", datetime.now(UTC), 0)

    assert isinstance(parsed, InvalidRecord)
    assert field not in parsed.fields
    assert any(
        issue.field == field and issue.code == "missing" for issue in parsed.issues
    )


def test_diagnostic_excludes_secrets_request_urls_profiles_and_nested_objects(
    monkeypatch, tmp_path: Path
) -> None:
    raw = raw_comment(text={"url": "https://example.com?key=secret-test-key"})
    raw["request_url"] = "https://example.com?key=secret-test-key"
    raw["key"] = "secret-test-key"
    raw["snippet"]["topLevelComment"]["snippet"]["authorDisplayName"] = "private-author"
    raw["snippet"]["topLevelComment"]["snippet"]["authorChannelId"] = {
        "value": "private-channel"
    }

    report, _ = run_pages(monkeypatch, tmp_path, [{"items": [raw]}])

    diagnostic = report.files["invalid_records"].read_text(encoding="utf-8")
    for forbidden in (
        "secret-test-key",
        "https://",
        "private-author",
        "private-channel",
        "authorDisplayName",
        "authorChannelId",
        "request_url",
        '"input"',
        '"ctx"',
    ):
        assert forbidden not in diagnostic
    assert report.status == "partial"
    assert report.counters.item_counts.invalid_records == 1
    assert report.counters.item_counts.excluded_by_period == 0
    assert json.loads(report.files["comments"].read_text(encoding="utf-8")) == []


def test_invalid_journal_failure_stops_requests_and_preserves_previous_page(
    monkeypatch, tmp_path: Path
) -> None:
    def fail(self, records):
        raise StorageError("invalid journal write failed")

    monkeypatch.setattr(RunStorage, "append_invalid_records", fail)
    report, service = run_pages(
        monkeypatch,
        tmp_path,
        [
            {"items": [raw_comment("valid")], "nextPageToken": "a"},
            {"items": [None], "nextPageToken": "b"},
        ],
    )

    assert report.status == "partial"
    assert len(list(iter_comments(report.files["comments_journal"]))) == 1
    assert service.commentThreads.return_value.list.return_value.execute.call_count == 2
    assert report.errors[0].reason == "storageFailed"


def test_counter_categories_must_sum_to_received_items() -> None:
    with pytest.raises(ValidationError):
        ItemCounts(received_items=2, saved_comments=1)


def test_report_version_is_explicit_and_settings_version_is_unchanged() -> None:
    data = {
        "run_id": "run",
        "started_at": datetime.now(UTC),
        "settings": CollectionSettings(),
    }
    with pytest.raises(ValidationError):
        RunReport(schema_version=1, **data)
    assert RunReport(**data).schema_version == 2
    assert CollectionSettings().schema_version == 1


def test_nonfinite_and_nested_values_are_not_saved_in_diagnostic() -> None:
    raw = raw_comment()
    raw["snippet"]["totalReplyCount"] = float("nan")
    parsed = parse_comment_thread(raw, "video", datetime.now(UTC), 0)
    assert isinstance(parsed, InvalidRecord)
    assert "totalReplyCount" not in parsed.fields
    assert "NaN" not in parsed.model_dump_json()


def test_active_key_in_invalid_field_is_omitted_from_diagnostic(
    monkeypatch, tmp_path: Path
) -> None:
    raw = raw_comment()
    raw["snippet"]["topLevelComment"]["snippet"]["publishedAt"] = (
        "https://example.com?key=secret-test-key"
    )

    report, _ = run_pages(monkeypatch, tmp_path, [{"items": [raw]}])

    records = invalid_records(report)
    assert "publishedAt" not in records[0].fields
    assert any(issue.code == "unsafe_value" for issue in records[0].issues)
    assert "secret-test-key" not in report.files["invalid_records"].read_text(
        encoding="utf-8"
    )


def test_invalid_records_with_same_id_are_not_discarded_as_duplicates(
    monkeypatch, tmp_path: Path
) -> None:
    first = raw_comment("same", None)
    second = raw_comment("same", 123)

    report, _ = run_pages(
        monkeypatch, tmp_path, [{"items": [first, second, raw_comment("same", "")]}]
    )

    assert report.counters.item_counts.invalid_records == 2
    assert report.counters.item_counts.saved_comments == 1
    assert report.counters.item_counts.duplicate_ids == 0
    assert len(invalid_records(report)) == 2


def test_data_errors_and_api_errors_are_reported_separately(
    monkeypatch, tmp_path: Path
) -> None:
    error = HttpError(
        httplib2.Response({"status": 403}),
        json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode(),
    )
    report, _ = run_pages(
        monkeypatch,
        tmp_path,
        [
            {"items": [None], "nextPageToken": "next"},
            error,
        ],
    )

    assert report.status == "partial"
    assert report.data_errors is True
    assert report.counters.item_counts.invalid_records == 1
    assert report.counters.item_counts.received_items == 1
    assert report.operations[0].stop_reason == "quota_exceeded"
    assert len(report.errors) == 1
    assert report.errors[0].reason == "quotaExceeded"
