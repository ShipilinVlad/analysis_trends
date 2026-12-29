from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from youtube_analytics import storage as storage_module
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    RetentionInfo,
    RunReport,
)
from youtube_analytics.storage import RunStorage


def test_new_run_records_utc_collection_anchor_and_deadline(tmp_path):
    started = datetime(2026, 12, 15, 18, 30, tzinfo=UTC)
    with patch.object(storage_module, "datetime") as clock:
        clock.now.return_value = started
        storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    retention = storage.report.retention
    assert retention.data_refreshed_at == storage.report.started_at == started
    assert retention.review_due_at == datetime(2027, 1, 14, 18, 30, tzinfo=UTC)
    saved = RunReport.model_validate_json(storage.report_path.read_text())
    assert saved.retention == retention


def test_later_append_and_both_exports_do_not_extend_deadline(tmp_path):
    started = datetime(2026, 1, 1, tzinfo=UTC)
    with patch.object(storage_module, "datetime") as clock:
        clock.now.return_value = started
        storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    original = storage.report.retention
    timestamp = started + timedelta(days=1)
    storage.append_comments(
        [
            CommentRecord(
                comment_id="parent",
                video_id="video",
                text="",
                published_at=timestamp,
                updated_at=timestamp,
                collected_at=timestamp,
            )
        ]
    )
    storage.export_json()
    storage.export_csv()
    saved = RunReport.model_validate_json(storage.report_path.read_text())
    restored = RunStorage(storage.directory, saved)
    restored.export_json()
    assert restored.report.retention == original
    assert original.review_due_at == datetime(2026, 1, 31, tzinfo=UTC)
    assert set(saved.files) >= {
        "report",
        "comments_journal",
        "invalid_records",
        "comments_json",
        "comments_csv",
    }


@pytest.mark.parametrize("change", ["extend", "remove"])
def test_report_updates_cannot_reset_retention(tmp_path, change):
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    original = storage.report_path.read_bytes()
    if change == "extend":
        current = storage.report.retention
        retention = RetentionInfo(
            data_refreshed_at=current.data_refreshed_at + timedelta(days=1),
            review_due_at=current.review_due_at + timedelta(days=1),
        )
    else:
        retention = None
    report = storage.report.model_copy(update={"retention": retention})
    with pytest.raises(StorageError, match="Срок хранения"):
        storage.write_report(report)
    assert storage.report_path.read_bytes() == original


def test_legacy_report_without_retention_stays_readable_and_not_refreshed(tmp_path):
    storage = RunStorage.create(CollectionSettings(output_dir=tmp_path))
    payload = storage.report.model_dump()
    payload.pop("retention")
    payload["started_at"] = datetime(2020, 1, 1, tzinfo=UTC)
    legacy = RunReport.model_validate(payload)
    assert legacy.retention is None
    restored = RunStorage(storage.directory, legacy)
    restored.export_json()
    assert restored.report.retention is None
    assert restored.report.started_at == datetime(2020, 1, 1, tzinfo=UTC)


def test_retention_normalizes_timezones():
    retention = RetentionInfo(
        data_refreshed_at="2026-11-11T07:00:00+07:00",
        review_due_at="2026-12-11T00:00:00Z",
    )
    assert retention.data_refreshed_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert retention.review_due_at == datetime(2026, 12, 11, tzinfo=UTC)


@pytest.mark.parametrize(
    "deadline",
    [
        "2026-11-11T00:00:00Z",
        "2026-11-10T00:00:00Z",
        "2026-12-12T00:00:00Z",
        "2026-12-11T00:00:00",
    ],
)
def test_retention_rejects_invalid_deadlines(deadline):
    with pytest.raises(ValidationError):
        RetentionInfo(data_refreshed_at="2026-11-11T00:00:00Z", review_due_at=deadline)
