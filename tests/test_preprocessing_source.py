import json
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from youtube_analytics import youtube_client
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    InvalidRecord,
    Operation,
    RecordIssue,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import SourceReadError, open_comment_source
from youtube_analytics.storage import RunStorage


def record(identifier, text="", parent_id=None):
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text=text,
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def source(root, comments=None, status=RunStatus.COMPLETED):
    storage = RunStorage.create(CollectionSettings(output_dir=root))
    comments = (
        [record("parent", ' 😀\r\n"цитата"  '), record("reply", "", "parent")]
        if comments is None
        else comments
    )
    storage.append_comments(comments)
    storage.write_report(
        RunReport.model_validate(
            storage.report.model_dump()
            | {
                "status": status,
                "finished_at": None
                if status == RunStatus.RUNNING
                else storage.report.started_at + timedelta(seconds=1),
            }
        )
    )
    return storage, comments


def test_reads_repeated_passes_without_api_or_source_changes(tmp_path, monkeypatch):
    storage, expected = source(tmp_path)
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in storage.directory.iterdir()
    }
    build = Mock(side_effect=AssertionError("API must not be used"))
    monkeypatch.setattr(youtube_client, "build", build)
    reader = open_comment_source(storage.report_path)
    assert list(reader.iter_comments()) == expected
    assert list(reader.iter_comments()) == expected
    assert reader.source.run_id == storage.report.run_id
    assert reader.source.saved_comments == 2
    assert reader.source.status == RunStatus.COMPLETED
    assert reader.source.retention == storage.report.retention
    build.assert_not_called()
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in storage.directory.iterdir()
    } == before


@pytest.mark.parametrize(
    "status",
    [RunStatus.PARTIAL, RunStatus.INTERRUPTED, RunStatus.FAILED, RunStatus.RUNNING],
)
def test_incomplete_source_status_is_preserved(tmp_path, status):
    storage, expected = source(tmp_path, status=status)
    reader = open_comment_source(storage.report_path)
    assert reader.source.status == status
    assert list(reader.iter_comments()) == expected


def test_empty_source_is_valid_when_report_count_is_zero(tmp_path):
    storage, _ = source(tmp_path, comments=[])
    reader = open_comment_source(storage.report_path)
    assert reader.source.saved_comments == 0
    assert list(reader.iter_comments()) == []


def test_legacy_retention_and_explicit_paths_do_not_follow_report_files(tmp_path):
    storage, expected = source(tmp_path / "source")
    payload = json.loads(storage.report_path.read_text())
    payload.pop("retention")
    payload["files"]["comments_journal"] = "/app/data/unavailable/comments.jsonl"
    storage.report_path.write_text(json.dumps(payload))
    before = storage.report_path.read_bytes()
    reader = open_comment_source(storage.report_path)
    assert reader.source.comments_path == storage.journal_path.resolve()
    assert reader.source.retention is None
    assert (
        reader.source.effective_retention.review_due_at
        == storage.report.started_at + timedelta(days=30)
    )
    assert list(reader.iter_comments()) == expected
    assert storage.report_path.read_bytes() == before


def test_explicit_journal_path_can_be_used(tmp_path):
    storage, expected = source(tmp_path)
    moved = storage.directory / "copied.jsonl"
    storage.journal_path.rename(moved)
    reader = open_comment_source(storage.report_path, moved)
    assert reader.source.comments_path == moved.resolve()
    assert list(reader.iter_comments()) == expected


@pytest.mark.parametrize("schema", [1, 3])
def test_unsupported_source_schema_is_rejected(tmp_path, schema):
    storage, _ = source(tmp_path)
    payload = json.loads(storage.report_path.read_text())
    payload["schema_version"] = schema
    storage.report_path.write_text(json.dumps(payload))
    with pytest.raises(SourceReadError) as caught:
        open_comment_source(storage.report_path)
    assert caught.value.issue.code == "invalid_source_report"


@pytest.mark.parametrize("raw", [b'{"secret-key":', b"\xff", b"[]"])
def test_bad_report_has_safe_error_without_source_data(tmp_path, raw):
    path = tmp_path / "report.json"
    path.write_bytes(raw)
    with pytest.raises(SourceReadError) as caught:
        open_comment_source(path)
    assert caught.value.issue.code == "invalid_source_report"
    assert "secret-key" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "raw", [b"\n", b'{"text":"private-key"}\n', b"{\n", b"\xff\n", b'{"private-key":']
)
def test_bad_second_line_is_detected_lazily_and_safely(tmp_path, raw):
    storage, expected = source(tmp_path)
    storage.journal_path.write_bytes(
        expected[0].model_dump_json().encode() + b"\n" + raw
    )
    reader = open_comment_source(storage.report_path)
    comments = reader.iter_comments()
    assert next(comments) == expected[0]
    with pytest.raises(SourceReadError) as caught:
        next(comments)
    assert caught.value.issue.code == "invalid_source_record"
    assert caught.value.issue.line_number == 2
    assert "private-key" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("count", [0, 1, 3])
def test_journal_count_must_match_report(tmp_path, count):
    storage, _ = source(tmp_path)
    storage.journal_path.write_text(
        "".join(
            record(f"id-{index}").model_dump_json() + "\n" for index in range(count)
        )
    )
    reader = open_comment_source(storage.report_path)
    received = []
    with pytest.raises(SourceReadError) as caught:
        received.extend(reader.iter_comments())
    assert caught.value.issue.code == "source_count_mismatch"
    assert len(received) == min(count, 2)


@pytest.mark.parametrize("change", ["report", "journal", "replace", "remove"])
def test_source_mutation_before_pass_is_detected(tmp_path, change):
    storage, _ = source(tmp_path)
    reader = open_comment_source(storage.report_path)
    if change == "report":
        with storage.report_path.open("a") as target:
            target.write(" ")
    elif change == "journal":
        with storage.journal_path.open("ab") as target:
            target.write(b"\n")
    elif change == "replace":
        replacement = storage.directory / "replacement.jsonl"
        replacement.write_bytes(storage.journal_path.read_bytes())
        replacement.replace(storage.journal_path)
    else:
        storage.journal_path.unlink()
    with pytest.raises(SourceReadError) as caught:
        list(reader.iter_comments())
    assert caught.value.issue.code == "source_changed"


@pytest.mark.parametrize("change", ["report", "journal"])
def test_source_mutation_during_pass_is_detected(tmp_path, change):
    storage, expected = source(tmp_path)
    reader = open_comment_source(storage.report_path)
    comments = reader.iter_comments()
    assert next(comments) == expected[0]
    path = storage.report_path if change == "report" else storage.journal_path
    with path.open("ab") as target:
        target.write(b"\n")
    with pytest.raises(SourceReadError) as caught:
        list(comments)
    assert caught.value.issue.code == "source_changed"


@pytest.mark.parametrize(
    "kind",
    ["missing_report", "report_directory", "missing_journal", "journal_directory"],
)
def test_missing_or_nonregular_input_is_rejected(tmp_path, kind):
    storage, _ = source(tmp_path)
    path = (
        storage.report_path
        if kind.startswith(("missing_report", "report_directory"))
        else storage.journal_path
    )
    path.unlink()
    if kind.endswith("directory"):
        path.mkdir()
    with pytest.raises(SourceReadError) as caught:
        open_comment_source(storage.report_path)
    assert caught.value.issue.code == (
        "invalid_source_report"
        if path == storage.report_path
        else "invalid_source_record"
    )


def test_invalid_records_are_not_read_as_comments(tmp_path):
    storage, expected = source(tmp_path, status=RunStatus.PARTIAL)
    storage.append_invalid_records(
        [
            InvalidRecord(
                operation=Operation.TOP_LEVEL_COMMENTS,
                video_id="video",
                item_index=2,
                collected_at=datetime.now(UTC),
                issues=(RecordIssue(field="textDisplay", code="missing"),),
            )
        ]
    )
    reader = open_comment_source(storage.report_path)
    assert reader.source.data_errors
    assert reader.source.invalid_records == 1
    assert list(reader.iter_comments()) == expected


def test_report_change_while_opening_source_is_detected(tmp_path, monkeypatch):
    storage, _ = source(tmp_path)
    original = Path.read_text

    def change_after_read(path, *args, **kwargs):
        text = original(path, *args, **kwargs)
        if path == storage.report_path:
            path.write_text(text + "\n")
        return text

    monkeypatch.setattr(Path, "read_text", change_after_read)
    with pytest.raises(SourceReadError) as caught:
        open_comment_source(storage.report_path)
    assert caught.value.issue.code == "source_changed"


def test_change_during_invalid_record_validation_does_not_expose_raw_error(
    tmp_path, monkeypatch
):
    storage, expected = source(tmp_path)
    storage.journal_path.write_bytes(
        expected[0].model_dump_json().encode() + b'\n{"text":"private-key"}\n'
    )
    reader = open_comment_source(storage.report_path)
    original = CommentRecord.model_validate_json

    def change_on_error(value):
        try:
            return original(value)
        except ValidationError:
            with storage.journal_path.open("ab") as target:
                target.write(b"\n")
            raise

    monkeypatch.setattr(CommentRecord, "model_validate_json", change_on_error)
    with pytest.raises(SourceReadError) as caught:
        list(reader.iter_comments())
    assert caught.value.issue.code == "source_changed"
    assert "private-key" not in "".join(traceback.format_exception(caught.value))


def test_titles_come_from_videos_json_next_to_journal(tmp_path):
    storage, _ = source(tmp_path)
    videos = storage.report_path.parent / "videos.json"
    videos.write_text(
        json.dumps(
            [
                {
                    "video_id": "video",
                    "title": "Tow Mater &amp; Lightning McQueen",
                    "published_at": "2026-11-11T00:00:00Z",
                }
            ]
        )
    )

    assert open_comment_source(storage.report_path).titles() == (
        "Tow Mater & Lightning McQueen",
    )


@pytest.mark.parametrize("content", [None, "not json", '[{"video_id": 1}]', "link"])
def test_missing_or_bad_videos_json_gives_no_titles(tmp_path, content):
    storage, _ = source(tmp_path)
    videos = storage.report_path.parent / "videos.json"
    if content == "link":
        target = tmp_path / "other.json"
        target.write_text('[{"video_id": "v", "title": "x", "published_at": null}]')
        videos.symlink_to(target)
    elif content is not None:
        videos.write_text(content)

    assert open_comment_source(storage.report_path).titles() == ()
