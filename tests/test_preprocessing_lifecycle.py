import json
import shutil
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import pytest
from pydantic import SecretStr

from youtube_analytics import cli, retention
from youtube_analytics import storage as storage_module
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Page,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import (
    PreparedComment,
    ownership,
    process_export,
)
from youtube_analytics.retention import delete_expired_runs, scan_retention
from youtube_analytics.runner import run_video_collection
from youtube_analytics.settings import save_settings
from youtube_analytics.storage import RunStorage

OLD = datetime(2020, 1, 1, tzinfo=UTC)
NOW = datetime(2026, 11, 11, tzinfo=UTC)


def source(root, *, old=False):
    with patch.object(storage_module, "datetime") as clock:
        clock.now.return_value = OLD if old else NOW
        storage = RunStorage.create(CollectionSettings(output_dir=root))
    timestamp = storage.report.started_at
    storage.append_comments(
        [
            CommentRecord(
                comment_id="parent",
                video_id="video",
                text="Почта a@example.com",
                published_at=timestamp,
                updated_at=timestamp,
                collected_at=timestamp,
            )
        ]
    )
    storage.write_report(
        RunReport.model_validate(
            storage.report.model_dump()
            | {
                "status": RunStatus.COMPLETED,
                "finished_at": timestamp + timedelta(seconds=1),
            }
        )
    )
    return storage


@pytest.mark.parametrize("legacy", [False, True])
def test_source_retention_covers_every_result_and_abandoned_index(tmp_path, legacy):
    root = tmp_path / "exports"
    storage = source(root, old=True)
    if legacy:
        payload = json.loads(storage.report_path.read_text())
        payload.pop("retention")
        storage.report_path.write_text(json.dumps(payload))
    originals = {path: path.read_bytes() for path in storage.directory.iterdir()}
    first = process_export(storage.report_path)

    def interrupt(progress):
        if progress.phase == "preparation" and progress.records == 1:
            raise KeyboardInterrupt

    second = process_export(storage.report_path, on_progress=interrupt)
    assert second.status == RunStatus.INTERRUPTED
    abandoned = storage.directory / "preprocessing" / ".prep_abandoned.tmp" / ".index"
    abandoned.mkdir(parents=True, mode=0o700)
    private_index = abandoned / "index.sqlite3"
    private_index.write_text("private-index-data")
    assert (
        first.retention.review_due_at
        == second.retention.review_due_at
        == OLD + timedelta(days=30)
    )
    scan = scan_retention(root, now=NOW)
    assert len(scan.expired_runs) == 1
    run = scan.expired_runs[0]
    assert set(run.files) >= {
        *first.files.values(),
        *second.files.values(),
        private_index,
    }
    assert run.legacy_retention is legacy
    assert {path: path.read_bytes() for path in originals} == originals
    external = tmp_path / "external-copy.txt"
    external.write_text("keep")
    result = delete_expired_runs(root, scan.expired_runs, now=NOW)
    assert result.deleted == (storage.directory,)
    assert not result.issues
    assert not storage.directory.exists()
    assert external.read_text() == "keep"


def test_new_working_files_invalidate_existing_cleanup_selection(tmp_path):
    storage = source(tmp_path, old=True)
    process_export(storage.report_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs
    work = storage.directory / "preprocessing" / ".prep_active.tmp"
    work.mkdir(mode=0o700)
    index = work / "index.sqlite3"
    index.write_text("private")
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert not result.deleted
    assert "изменилась" in result.issues[0].message
    assert index.read_text() == "private"


def test_external_output_is_rejected_before_any_output_creation(tmp_path):
    storage = source(tmp_path / "source")
    external = tmp_path / "external"
    with pytest.raises(StorageError, match="Производные файлы"):
        process_export(storage.report_path, output_dir=external)
    assert not external.exists()
    assert not (storage.directory / "preprocessing").exists()


def test_nested_output_remains_in_same_cleanup_scope(tmp_path):
    storage = source(tmp_path, old=True)
    report = process_export(
        storage.report_path, output_dir=storage.directory / "preprocessing" / "custom"
    )
    run = scan_retention(tmp_path, now=NOW).expired_runs[0]
    assert set(report.files.values()) <= set(run.files)
    assert delete_expired_runs(tmp_path, (run,), now=NOW).deleted == (
        storage.directory,
    )


@pytest.mark.parametrize("kind", ["output", "child", "journal"])
def test_symlink_cannot_move_processing_outside_source_scope(tmp_path, kind):
    storage = source(tmp_path / "source")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    requested = None
    if kind == "journal":
        copy = outside / "comments.jsonl"
        copy.write_bytes(storage.journal_path.read_bytes())
        storage.journal_path.unlink()
        storage.journal_path.symlink_to(copy)
    elif kind == "output":
        (storage.directory / "preprocessing").symlink_to(
            outside, target_is_directory=True
        )
    else:
        base = storage.directory / "preprocessing"
        base.mkdir()
        requested = base / "linked"
        requested.symlink_to(outside, target_is_directory=True)
    with pytest.raises(StorageError):
        process_export(storage.report_path, output_dir=requested)
    assert (outside / "keep.txt").read_text() == "keep"
    assert not list(outside.glob("prep_*"))


def test_renamed_unmanaged_source_is_rejected_but_preserved_run_name_is_portable(
    tmp_path,
):
    storage = source(tmp_path / "original")
    copy = tmp_path / "copy" / storage.directory.name
    shutil.copytree(storage.directory, copy)
    report = process_export(copy / "report.json")
    assert report.source.run_id == storage.report.run_id
    assert report.files["report"].is_relative_to(copy)
    renamed = tmp_path / "renamed"
    copy.rename(renamed)
    with pytest.raises(StorageError, match="папки исходного запуска"):
        process_export(renamed / "report.json")


@pytest.mark.parametrize("export_format", ["json", "csv"])
def test_collection_then_preprocessing_keeps_collection_files_unchanged(
    tmp_path, export_format
):
    class Client:
        def fetch_comment_threads(self, video_id, page_token=None):
            timestamp = datetime.now(UTC)
            return Page(
                items=(
                    CommentThread(
                        comment=CommentRecord(
                            comment_id="parent",
                            video_id=video_id,
                            text="  Не согласен! 😀 a@example.com ",
                            published_at=timestamp,
                            updated_at=timestamp,
                            collected_at=timestamp,
                        )
                    ),
                )
            )

    config = CollectionSettings(
        output_dir=tmp_path, export_format=export_format, include_replies=False
    )
    collected = run_video_collection(Client(), "video", config)
    directory = collected.files["report"].parent
    assert not (directory / "preprocessing").exists()
    before = {path: path.read_bytes() for path in directory.iterdir()}
    report = process_export(collected.files["report"])
    assert report.status == RunStatus.COMPLETED
    assert report.source.run_id == collected.run_id
    assert report.retention == collected.retention
    row = PreparedComment.model_validate_json(
        report.files["prepared_comments"].read_text()
    )
    assert row.masked_text == "Не согласен! 😀 [EMAIL]"
    assert {path: path.read_bytes() for path in before} == before


def test_cleanup_refusal_keeps_derived_data_and_repeats_warning(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "exports"
    storage = source(root, old=True)
    report = process_export(storage.report_path)
    before = {path: path.read_bytes() for path in report.files.values()}
    settings_path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=root), settings_path)
    with patch.object(retention, "datetime") as clock:
        clock.now.return_value = NOW
        for _ in range(2):
            commands = iter(["cleanup", "all", "нет", "help", "exit"])
            monkeypatch.setattr(
                "builtins.input", lambda prompt, answers=commands: next(answers)
            )
            cli.run_console(settings_path)
            output = capsys.readouterr().out
            assert "Просроченных папок: 1" in output
            assert "prepared_comments.jsonl" in output
            assert "preprocessing_report.json" in output
            assert "Очистка отменена" in output
    assert {path: path.read_bytes() for path in before} == before


def test_collect_does_not_automatically_process_or_clean_existing_runs(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "exports"
    old = source(root, old=True)
    derived = process_export(old.report_path)
    before = {path: path.read_bytes() for path in derived.files.values()}
    settings_path = tmp_path / "settings.json"
    save_settings(
        CollectionSettings(output_dir=root, include_replies=False), settings_path
    )
    timestamp = datetime.now(UTC)
    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock()
    client.fetch_comment_threads.return_value = Page(
        items=(
            CommentThread(
                comment=CommentRecord(
                    comment_id="new",
                    video_id="e_fYtlqpqjs",
                    text="",
                    published_at=timestamp,
                    updated_at=timestamp,
                    collected_at=timestamp,
                )
            ),
        )
    )
    monkeypatch.setattr(cli, "YouTubeClient", Mock(return_value=client))
    monkeypatch.setattr(
        cli,
        "EnvironmentSettings",
        lambda: Mock(youtube_api_key=SecretStr("test-key"), in_docker=False),
    )
    processor = Mock(side_effect=AssertionError("Must stay separate"))
    cleaner = Mock(side_effect=AssertionError("Must require a separate command"))
    monkeypatch.setattr(cli, "process_export", processor)
    monkeypatch.setattr(cli, "delete_expired_runs", cleaner)
    commands = iter(["collect-video", "e_fYtlqpqjs", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    cli.run_console(settings_path)
    processor.assert_not_called()
    cleaner.assert_not_called()
    assert {path: path.read_bytes() for path in before} == before
    newer = next(path for path in root.iterdir() if path != old.directory)
    assert not (newer / "preprocessing").exists()


def test_ownership_inspection_error_is_safe_and_creates_no_output(
    tmp_path, monkeypatch
):
    storage = source(tmp_path)
    monkeypatch.setattr(
        ownership, "_inspect_run", Mock(side_effect=PermissionError("private-key"))
    )
    with pytest.raises(StorageError, match="Не удалось проверить") as caught:
        process_export(storage.report_path)
    assert "private-key" not in str(caught.value)
    assert not (storage.directory / "preprocessing").exists()
