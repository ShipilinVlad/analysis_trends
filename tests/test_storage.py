from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics import storage as storage_module
from youtube_analytics.collector import collect_top_level_comments
from youtube_analytics.errors import QuotaExceededError, StorageError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    RunReport,
    RunStatus,
    StopReason,
)
from youtube_analytics.storage import RunStorage, iter_comments


def comment(comment_id: str, parent_id: str | None = None) -> CommentRecord:
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=comment_id,
        video_id="video",
        parent_id=parent_id,
        text='  Текст 😀\n"цитата", ссылка https://example.com  ',
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def test_creates_independent_runs_with_settings_snapshot(tmp_path: Path) -> None:
    settings = CollectionSettings(output_dir=tmp_path / "exports")
    first = RunStorage.create(settings)
    second = RunStorage.create(settings)

    assert first.directory != second.directory
    assert first.directory.parent == settings.output_dir
    assert first.report.run_id == first.directory.name
    assert first.journal_path.read_bytes() == b""
    report = RunReport.model_validate_json(
        first.report_path.read_text(encoding="utf-8")
    )
    assert report == first.report
    assert report.status == RunStatus.RUNNING
    assert report.settings == settings
    assert report.finished_at is None
    assert report.files["comments_journal"] == first.journal_path
    assert "youtube_api_key" not in report.model_dump_json()


def test_appends_pages_and_updates_separate_counts(tmp_path: Path) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    records = [comment("parent"), comment("reply", "parent")]

    storage.append_comments(records[:1])
    storage.append_comments(records[1:])
    storage.append_comments([])

    lines = storage.journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [CommentRecord.model_validate_json(line) for line in lines] == records
    report = RunReport.model_validate_json(
        storage.report_path.read_text(encoding="utf-8")
    )
    assert report.counters.top_level_comments == 1
    assert report.counters.replies == 1
    assert storage.report == report


def test_report_replace_failure_preserves_previous_report_and_journal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    previous = storage.report
    original = storage.report_path.read_bytes()

    def fail(*args, **kwargs) -> None:
        raise OSError("test failure")

    monkeypatch.setattr(Path, "replace", fail)

    with pytest.raises(StorageError, match="отчёт"):
        storage.append_comments([comment("parent")])

    assert storage.report_path.read_bytes() == original
    assert storage.report == previous
    assert len(storage.journal_path.read_text(encoding="utf-8").splitlines()) == 1
    assert sorted(path.name for path in storage.directory.iterdir()) == [
        "comments.jsonl",
        "invalid_records.jsonl",
        "report.json",
    ]


def test_journal_flush_failure_keeps_previous_pages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    storage.append_comments([comment("first")])
    original = storage.journal_path.read_bytes()

    def fail(*args, **kwargs) -> None:
        raise OSError("test failure")

    monkeypatch.setattr(storage_module.os, "fsync", fail)

    with pytest.raises(StorageError, match="журнал"):
        storage.append_comments([comment("second")])

    assert storage.journal_path.read_bytes().startswith(original)
    assert storage.report.counters.top_level_comments == 1


def test_deleted_journal_is_not_silently_recreated(tmp_path: Path) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    storage.journal_path.unlink()

    with pytest.raises(StorageError, match="журнал"):
        storage.append_comments([comment("parent")])

    assert not storage.journal_path.exists()


def test_rejects_report_for_different_run(tmp_path: Path) -> None:
    first = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    second = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    original = first.report_path.read_bytes()

    with pytest.raises(StorageError, match="другому запуску"):
        first.write_report(second.report)

    assert first.report_path.read_bytes() == original


def test_creation_failure_is_reported(tmp_path: Path) -> None:
    parent = tmp_path / "file"
    parent.write_text("existing file", encoding="utf-8")

    with pytest.raises(StorageError, match="папку запуска"):
        RunStorage.create(CollectionSettings(output_dir=parent / "exports"))

    assert parent.read_text(encoding="utf-8") == "existing file"


def test_collector_journals_page_before_next_request_and_preserves_it_on_quota(
    tmp_path: Path,
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))

    class Client:
        def fetch_comment_threads(
            self, video_id: str, page_token: str | None = None
        ) -> Page[CommentThread]:
            assert storage.report_path.exists()
            if page_token is None:
                return Page(
                    items=(CommentThread(comment=comment("first")),),
                    next_page_token="next",
                )
            lines = storage.journal_path.read_text(encoding="utf-8").splitlines()
            assert len(lines) == 1
            assert storage.report.counters.top_level_comments == 1
            raise QuotaExceededError("quota", code=403, reason="quotaExceeded")

    result = collect_top_level_comments(
        Client(),
        "video",
        storage.report.settings,
        lambda page: storage.append_comments(tuple(item.comment for item in page)),
    )

    assert result.operation.stop_reason == StopReason.QUOTA_EXCEEDED
    assert result.operation.collected == 1
    assert storage.journal_path.exists()


import json


def test_json_export_preserves_comments_and_updates_report(tmp_path: Path) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    records = [comment("parent"), comment("reply", "parent")]
    storage.append_comments(records[:1])
    storage.append_comments(records[1:])
    journal = storage.journal_path.read_bytes()

    export_path = storage.export_json()

    payload = json.loads(export_path.read_text(encoding="utf-8"))
    assert [CommentRecord.model_validate(item) for item in payload] == records
    assert list(iter_comments(storage.journal_path)) == records
    assert storage.journal_path.read_bytes() == journal
    report = RunReport.model_validate_json(
        storage.report_path.read_text(encoding="utf-8")
    )
    assert report.files["comments"] == export_path
    assert report.counters.top_level_comments == 1
    assert report.counters.replies == 1
    assert report.status == RunStatus.RUNNING


def test_empty_journal_exports_empty_array(tmp_path: Path) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))

    export_path = storage.export_json()

    assert json.loads(export_path.read_text(encoding="utf-8")) == []


def test_json_can_be_exported_again_from_saved_journal(tmp_path: Path) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    storage.append_comments([comment("parent")])
    export_path = storage.export_json()
    original = export_path.read_bytes()
    export_path.unlink()
    report = RunReport.model_validate_json(
        storage.report_path.read_text(encoding="utf-8")
    )
    restored = RunStorage(storage.directory, report)

    assert restored.export_json().read_bytes() == original


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        (b'{"comment_id":', "Незавершённая строка журнала: 2"),
        (b'{"comment_id":\n', "Некорректная запись в строке журнала: 2"),
        (b"{}\n", "Некорректная запись в строке журнала: 2"),
        (b"\xff\n", "Не удалось прочитать журнал"),
    ],
)
def test_invalid_journal_preserves_previous_export(
    tmp_path: Path, suffix: bytes, message: str
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    storage.append_comments([comment("parent")])
    export_path = storage.export_json()
    original = export_path.read_bytes()
    report = storage.report_path.read_bytes()
    with storage.journal_path.open("ab") as journal:
        journal.write(suffix)
    damaged_journal = storage.journal_path.read_bytes()

    with pytest.raises(StorageError, match=message):
        storage.export_json()

    assert export_path.read_bytes() == original
    assert storage.journal_path.read_bytes() == damaged_journal
    assert storage.report_path.read_bytes() == report
    assert not list(storage.directory.glob("*.tmp"))


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_export_write_failure_preserves_previous_export_and_journal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, operation: str
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    storage.append_comments([comment("parent")])
    export_path = storage.export_json()
    original = export_path.read_bytes()
    storage.append_comments([comment("reply", "parent")])
    journal = storage.journal_path.read_bytes()

    def fail(*args, **kwargs) -> None:
        raise OSError("test failure")

    if operation == "fsync":
        monkeypatch.setattr(storage_module.os, "fsync", fail)
    else:
        monkeypatch.setattr(Path, "replace", fail)

    with pytest.raises(StorageError, match="JSON-экспорт"):
        storage.export_json()

    assert export_path.read_bytes() == original
    assert storage.journal_path.read_bytes() == journal
    assert not list(storage.directory.glob("*.tmp"))


def test_report_failure_after_export_keeps_generated_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    records = [comment("parent")]
    storage.append_comments(records)

    def fail(report: RunReport) -> None:
        raise StorageError("Не удалось сохранить отчёт запуска")

    monkeypatch.setattr(storage, "write_report", fail)

    with pytest.raises(StorageError, match="отчёт"):
        storage.export_json()

    export = storage.directory / "comments.json"
    assert [
        CommentRecord.model_validate(item)
        for item in json.loads(export.read_text(encoding="utf-8"))
    ] == records
    assert list(iter_comments(storage.journal_path)) == records
