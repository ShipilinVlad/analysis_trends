import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from youtube_analytics import cli
from youtube_analytics import storage as storage_module
from youtube_analytics.errors import StorageError
from youtube_analytics.models import CollectionSettings
from youtube_analytics.retention import scan_retention
from youtube_analytics.settings import save_settings
from youtube_analytics.storage import RunStorage

START = datetime(2020, 1, 1, 12, 30, tzinfo=UTC)
DUE = START + timedelta(days=30)


def create_run(root, started=START):
    with patch.object(storage_module, "datetime") as clock:
        clock.now.return_value = started
        return RunStorage.create(CollectionSettings(output_dir=root))


@pytest.mark.parametrize("offset,expired", [(-1, False), (0, True), (1, True)])
def test_expiration_boundary_uses_report_deadline_not_file_time(
    tmp_path, offset, expired
):
    storage = create_run(tmp_path)
    storage.export_json()
    storage.export_csv()
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in storage.directory.iterdir()
    }
    scan = scan_retention(tmp_path, now=DUE + timedelta(microseconds=offset))
    assert not scan.issues
    assert len(scan.runs) == 1
    run = scan.runs[0]
    assert run.expired is expired
    assert bool(scan.expired_runs) is expired
    assert run.review_due_at == DUE
    assert not run.legacy_retention
    assert set(run.files) == set(before)
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in storage.directory.iterdir()
    } == before


def test_legacy_report_uses_collection_start_and_remains_unchanged(tmp_path):
    storage = create_run(tmp_path)
    payload = json.loads(storage.report_path.read_text())
    payload.pop("retention")
    storage.report_path.write_text(json.dumps(payload))
    original = storage.report_path.read_bytes()
    scan = scan_retention(tmp_path, now=DUE)
    assert scan.expired_runs[0].legacy_retention
    assert scan.expired_runs[0].review_due_at == DUE
    assert storage.report_path.read_bytes() == original


def test_missing_output_does_not_get_created(tmp_path):
    root = tmp_path / "missing"
    scan = scan_retention(root, now=DUE)
    assert scan.runs == scan.issues == ()
    assert not root.exists()


def test_report_paths_are_ignored_and_actual_nested_files_are_listed(tmp_path):
    root = tmp_path / "output"
    storage = create_run(root)
    external = tmp_path / "outside.txt"
    external.write_text("private")
    nested = storage.directory / "derived"
    nested.mkdir()
    prepared = nested / "prepared.jsonl"
    prepared.write_text("{}\n")
    payload = json.loads(storage.report_path.read_text())
    payload["files"]["external"] = str(external)
    storage.report_path.write_text(json.dumps(payload))
    scan = scan_retention(root, now=DUE)
    assert prepared in scan.expired_runs[0].files
    assert external not in scan.expired_runs[0].files
    assert external.read_text() == "private"


def test_unrelated_folders_and_files_are_ignored(tmp_path):
    unrelated = tmp_path / "notes"
    unrelated.mkdir()
    (unrelated / "report.json").write_text("invalid")
    (tmp_path / "notes.txt").write_text("unrelated")
    scan = scan_retention(tmp_path, now=DUE)
    assert scan.runs == scan.issues == ()


@pytest.mark.parametrize("kind", ["invalid", "missing", "run_id"])
def test_bad_report_does_not_hide_valid_expired_run(tmp_path, kind):
    good = create_run(tmp_path)
    bad = create_run(tmp_path)
    if kind == "invalid":
        bad.report_path.write_text('{"secret-key":')
    elif kind == "missing":
        bad.report_path.unlink()
    else:
        payload = json.loads(bad.report_path.read_text())
        payload["run_id"] = "unrelated"
        bad.report_path.write_text(json.dumps(payload))
    scan = scan_retention(tmp_path, now=DUE)
    assert [run.directory for run in scan.expired_runs] == [good.directory]
    assert len(scan.issues) == 1
    assert scan.issues[0].directory == bad.directory
    assert "secret-key" not in scan.issues[0].message


@pytest.mark.parametrize("kind", ["directory", "report", "file", "nested"])
def test_symlinks_are_reported_without_following_external_paths(tmp_path, kind):
    root = tmp_path / "output"
    external = tmp_path / "outside"
    external.mkdir()
    victim = external / "keep.txt"
    victim.write_text("private")
    storage = create_run(root)
    if kind == "directory":
        for path in storage.directory.iterdir():
            path.unlink()
        storage.directory.rmdir()
        storage.directory.symlink_to(external, target_is_directory=True)
    elif kind == "report":
        storage.report_path.unlink()
        storage.report_path.symlink_to(victim)
    elif kind == "file":
        (storage.directory / "alias.txt").symlink_to(victim)
    else:
        (storage.directory / "nested").symlink_to(external, target_is_directory=True)
    scan = scan_retention(root, now=DUE)
    assert scan.runs == ()
    assert len(scan.issues) == 1
    assert "ссыл" in scan.issues[0].message or "report.json" in scan.issues[0].message
    assert victim.read_text() == "private"


def test_unreadable_report_is_reported_without_raw_exception(tmp_path, monkeypatch):
    storage = create_run(tmp_path)
    original = Path.read_text

    def fail(self, *args, **kwargs):
        if self == storage.report_path:
            raise PermissionError("secret-key")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail)
    scan = scan_retention(tmp_path, now=DUE)
    assert scan.runs == ()
    assert len(scan.issues) == 1
    assert "secret-key" not in scan.issues[0].message


def test_naive_reference_date_is_rejected(tmp_path):
    with pytest.raises(StorageError, match="часовым поясом"):
        scan_retention(tmp_path, now=datetime(2026, 1, 1))


def test_console_repeats_warning_and_lists_files_without_mutation(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "output"
    storage = create_run(root)
    storage.export_json()
    storage.export_csv()
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=root), path)
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    original = {file: file.read_bytes() for file in storage.directory.iterdir()}
    for _ in range(2):
        commands = iter(["help", "exit"])
        monkeypatch.setattr(
            "builtins.input", lambda prompt, answers=commands: next(answers)
        )
        cli.run_console(path)
        output = capsys.readouterr().out
        assert "Просроченных папок: 1" in output
        for name in (
            "report.json",
            "comments.jsonl",
            "invalid_records.jsonl",
            "comments.json",
            "comments.csv",
        ):
            assert name in output
        assert "help - показать справку" in output
    constructor.assert_not_called()
    assert {file: file.read_bytes() for file in storage.directory.iterdir()} == original


def test_console_reports_bad_folder_but_keeps_help_available(
    tmp_path, monkeypatch, capsys
):
    storage = create_run(tmp_path / "output")
    storage.report_path.write_text("invalid-secret-key")
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=tmp_path / "output"), path)
    commands = iter(["help", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    cli.run_console(path)
    output = capsys.readouterr().out
    assert "Некорректный отчёт запуска" in output
    assert "help - показать справку" in output
    assert "invalid-secret-key" not in output
