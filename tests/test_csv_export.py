import csv
import json
import signal
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics import storage as storage_module
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    InvalidRecord,
    Operation,
    RecordIssue,
    RunReport,
)
from youtube_analytics.storage import RunStorage


def record(identifier, text, parent_id=None):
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


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_csv_and_json_round_trip_preserves_all_fields_and_text(tmp_path):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path, export_format="csv")
    )
    texts = [
        "",
        "   ",
        '😀, "цитата"\nстрока\r\nстрока\rконец',
        "=SUM(A1:A2)",
        "+123",
        "@name",
        "-текст",
    ]
    records = [
        record(f"id-{index}", text, None if index == 0 else "id-0")
        for index, text in enumerate(texts)
    ]
    storage.append_comments(records)
    journal = storage.journal_path.read_bytes()
    counters = storage.report.counters
    json_path = storage.export_json()
    csv_path = storage.export_comments()
    rows = read_csv(csv_path)
    restored = [
        CommentRecord.model_validate(row | {"parent_id": row["parent_id"] or None})
        for row in rows
    ]
    assert restored == records
    assert [item.model_dump(mode="json") for item in restored] == json.loads(
        json_path.read_text()
    )
    assert rows[0]["text"] == rows[0]["parent_id"] == ""
    assert [row["text"] for row in rows] == texts
    assert list(rows[0]) == list(CommentRecord.model_fields)
    assert rows[0]["published_at"] == "2026-11-11T00:00:00Z"
    assert (
        storage.report.files["comments_csv"]
        == storage.report.files["comments"]
        == csv_path
    )
    assert storage.report.files["comments_json"] == json_path
    assert storage.report.counters == counters
    assert storage.journal_path.read_bytes() == journal
    assert (
        RunReport.model_validate_json(storage.report_path.read_text()) == storage.report
    )


def test_empty_csv_has_header_and_can_be_reexported_from_saved_report(tmp_path):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path, export_format="csv")
    )
    path = storage.export_comments()
    assert read_csv(path) == []
    with path.open(encoding="utf-8", newline="") as source:
        assert next(csv.reader(source)) == list(CommentRecord.model_fields)
    original = path.read_bytes()
    restored = RunStorage(
        storage.directory,
        RunReport.model_validate_json(storage.report_path.read_text()),
    )
    path.unlink()
    assert restored.export_comments().read_bytes() == original


def test_csv_excludes_invalid_records(tmp_path):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path, export_format="csv")
    )
    storage.append_comments([record("parent", "")])
    storage.append_invalid_records(
        [
            InvalidRecord(
                operation=Operation.TOP_LEVEL_COMMENTS,
                video_id="video",
                item_index=1,
                collected_at=datetime(2026, 11, 11, tzinfo=UTC),
                issues=(RecordIssue(field="textDisplay", code="missing"),),
            )
        ]
    )
    path = storage.export_comments()
    assert [row["comment_id"] for row in read_csv(path)] == ["parent"]
    assert storage.report.counters.item_counts.invalid_records == 1
    assert storage.report.data_errors


@pytest.mark.parametrize("failure", ["fsync", "replace", "truncated"])
def test_csv_failure_keeps_previous_export_and_journal(tmp_path, monkeypatch, failure):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path, export_format="csv")
    )
    storage.append_comments([record("parent", "текст")])
    path = storage.export_comments()
    original = path.read_bytes()
    storage.append_comments([record("reply", "ответ", "parent")])
    if failure == "truncated":
        with storage.journal_path.open("ab") as target:
            target.write(b'{"incomplete":')
    else:

        def fail(*args, **kwargs):
            raise OSError("write failed")

        monkeypatch.setattr(
            storage_module.os if failure == "fsync" else Path, failure, fail
        )
    journal = storage.journal_path.read_bytes()
    report = storage.report_path.read_bytes()
    with pytest.raises(StorageError):
        storage.export_comments()
    assert path.read_bytes() == original
    assert storage.journal_path.read_bytes() == journal
    assert storage.report_path.read_bytes() == report
    assert not list(storage.directory.glob(".*.tmp"))


def test_csv_interrupt_finishes_export_and_records_path(tmp_path, monkeypatch):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path, export_format="csv")
    )
    storage.append_comments([record("parent", 'строка\n"цитата"')])
    original = Path.replace

    def interrupt(self, target):
        result = original(self, target)
        if target.name == "comments.csv":
            signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        storage.export_comments()
    assert read_csv(storage.report.files["comments"])[0]["text"] == 'строка\n"цитата"'
    assert (
        RunReport.model_validate_json(storage.report_path.read_text()) == storage.report
    )
