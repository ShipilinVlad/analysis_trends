import json
import shutil
import signal
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock, patch

import pytest

from youtube_analytics import cli, retention
from youtube_analytics import storage as storage_module
from youtube_analytics.models import CollectionSettings
from youtube_analytics.retention import delete_expired_runs, scan_retention
from youtube_analytics.settings import save_settings
from youtube_analytics.storage import RunStorage

NOW = datetime(2026, 11, 11, tzinfo=UTC)
OLD = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def fixed_reference_time():
    with patch.object(retention, "datetime") as clock:
        clock.now.return_value = NOW
        yield


def create_run(root, started=OLD):
    with patch.object(storage_module, "datetime") as clock:
        clock.now.return_value = started
        storage = RunStorage.create(CollectionSettings(output_dir=root))
    storage.export_json()
    storage.export_csv()
    return storage


def commands(monkeypatch, values):
    answers = iter(values)

    def read(prompt):
        value = next(answers)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)


def test_delete_only_selected_expired_run_with_all_files(tmp_path):
    first = create_run(tmp_path)
    second = create_run(tmp_path)
    fresh = create_run(tmp_path, NOW)
    nested = first.directory / "derived"
    nested.mkdir()
    (nested / "prepared.jsonl").write_text("{}\n")
    selected = next(
        run
        for run in scan_retention(tmp_path, now=NOW).expired_runs
        if run.directory == first.directory
    )
    result = delete_expired_runs(tmp_path, (selected, selected), now=NOW)
    assert result.deleted == (first.directory,)
    assert not result.issues
    assert not first.directory.exists()
    assert second.report_path.exists() and fresh.report_path.exists()


def test_unexpired_run_cannot_be_deleted(tmp_path):
    storage = create_run(tmp_path, NOW)
    run = scan_retention(tmp_path, now=NOW).runs[0]
    result = delete_expired_runs(tmp_path, (replace(run, expired=True),), now=NOW)
    assert not result.deleted
    assert "не истёк" in result.issues[0].message
    assert storage.report_path.exists()


@pytest.mark.parametrize("change", ["append", "new_file", "remove"])
def test_changed_run_is_not_deleted(tmp_path, change):
    storage = create_run(tmp_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs
    if change == "append":
        storage.journal_path.write_text("changed\n")
    elif change == "new_file":
        (storage.directory / "new.txt").write_text("new")
    else:
        storage.journal_path.unlink()
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert not result.deleted
    assert "изменилась" in result.issues[0].message
    assert storage.directory.exists()


def test_foreign_run_and_parent_traversal_cannot_be_deleted(tmp_path):
    root = tmp_path / "output"
    root.mkdir()
    outside = create_run(tmp_path / "outside")
    foreign = scan_retention(tmp_path / "outside", now=NOW).expired_runs[0]
    result = delete_expired_runs(
        root, (foreign, replace(foreign, run_id="../outside")), now=NOW
    )
    assert not result.deleted
    assert result.issues
    assert outside.report_path.exists()


def test_paths_from_report_are_not_deleted(tmp_path):
    root = tmp_path / "output"
    storage = create_run(root)
    victim = tmp_path / "external.txt"
    victim.write_text("keep")
    payload = json.loads(storage.report_path.read_text())
    payload["files"]["external"] = str(victim)
    storage.report_path.write_text(json.dumps(payload))
    selected = scan_retention(root, now=NOW).expired_runs
    result = delete_expired_runs(root, selected, now=NOW)
    assert result.deleted == (storage.directory,)
    assert victim.read_text() == "keep"


def test_directory_symlink_substitution_is_rejected(tmp_path):
    root = tmp_path / "output"
    storage = create_run(root)
    selected = scan_retention(root, now=NOW).expired_runs
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "keep.txt"
    victim.write_text("keep")
    shutil.rmtree(storage.directory)
    storage.directory.symlink_to(outside, target_is_directory=True)
    result = delete_expired_runs(root, selected, now=NOW)
    assert not result.deleted
    assert result.issues
    assert victim.read_text() == "keep"


def test_replacement_directory_with_copied_files_is_rejected(tmp_path):
    root = tmp_path / "output"
    storage = create_run(root)
    selected = scan_retention(root, now=NOW).expired_runs
    moved = tmp_path / "original"
    storage.directory.rename(moved)
    shutil.copytree(moved, storage.directory)
    result = delete_expired_runs(root, selected, now=NOW)
    assert not result.deleted
    assert "изменилась" in result.issues[0].message
    assert moved.exists() and storage.directory.exists()


def test_junction_is_rejected_before_delete(tmp_path, monkeypatch):
    storage = create_run(tmp_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs
    original = type(storage.directory).is_junction
    monkeypatch.setattr(
        type(storage.directory),
        "is_junction",
        lambda path: path == storage.directory or original(path),
    )
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert not result.deleted
    assert result.issues
    assert storage.report_path.exists()


def test_removal_failure_is_reported_and_other_selected_run_is_deleted(
    tmp_path, monkeypatch
):
    first = create_run(tmp_path)
    second = create_run(tmp_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs
    original = shutil.rmtree

    def fail(directory):
        if directory == first.directory:
            raise PermissionError("secret-key")
        original(directory)

    monkeypatch.setattr(retention.shutil, "rmtree", fail)
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert result.deleted == (second.directory,)
    assert len(result.issues) == 1
    assert "secret-key" not in result.issues[0].message
    assert first.report_path.exists()


def test_partial_removal_failure_is_not_reported_as_success(tmp_path, monkeypatch):
    storage = create_run(tmp_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs

    def fail(directory):
        storage.journal_path.unlink()
        raise OSError("failed")

    monkeypatch.setattr(retention.shutil, "rmtree", fail)
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert not result.deleted
    assert "полностью удалить" in result.issues[0].message
    assert storage.directory.exists()


def test_sigint_finishes_current_deletion_and_preserves_next_run(tmp_path, monkeypatch):
    create_run(tmp_path)
    create_run(tmp_path)
    selected = scan_retention(tmp_path, now=NOW).expired_runs
    original = shutil.rmtree

    def interrupt(directory):
        original(directory)
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(retention.shutil, "rmtree", interrupt)
    result = delete_expired_runs(tmp_path, selected, now=NOW)
    assert result.interrupted
    assert result.deleted == (selected[0].directory,)
    assert not selected[0].directory.exists()
    assert selected[1].directory.exists()


@pytest.mark.parametrize(
    "values",
    [
        ["back"],
        ["all", "нет"],
        ["all", ""],
        ["all", "back"],
        ["all", KeyboardInterrupt()],
        [EOFError()],
    ],
)
def test_console_does_not_delete_without_explicit_confirmation(
    tmp_path, monkeypatch, capsys, values
):
    storage = create_run(tmp_path / "output")
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=tmp_path / "output"), path)
    before = {file: file.read_bytes() for file in storage.directory.iterdir()}
    constructor = Mock()
    monkeypatch.setattr(cli, "YouTubeClient", constructor)
    commands(monkeypatch, ["cleanup", *values, "help", "exit"])
    cli.run_console(path)
    assert {file: file.read_bytes() for file in storage.directory.iterdir()} == before
    output = capsys.readouterr().out
    assert "Очистка отменена" in output
    assert "help - показать справку" in output
    constructor.assert_not_called()


def test_console_validates_selection_and_deletes_only_selected(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "output"
    create_run(root)
    create_run(root)
    selected = scan_retention(root).expired_runs
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=root), path)
    commands(
        monkeypatch, ["cleanup", "0", "text", "99", "", "1 1", " ДА ", "help", "exit"]
    )
    cli.run_console(path)
    assert not selected[0].directory.exists()
    assert selected[1].directory.exists()
    output = capsys.readouterr().out
    assert output.count("Введите номера из списка") == 4
    assert "Будут удалены папки со всеми файлами" in output
    assert "Удалено:" in output
    assert "help - показать справку" in output


def test_console_all_deletes_expired_but_keeps_fresh_and_unrelated(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path / "output"
    old = create_run(root)
    fresh = create_run(root, NOW)
    unrelated = root / "notes"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep")
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=root), path)
    commands(monkeypatch, ["cleanup", "all", "да", "exit"])
    cli.run_console(path)
    assert not old.directory.exists()
    assert fresh.report_path.exists()
    assert (unrelated / "keep.txt").read_text() == "keep"
    assert "Удалено:" in capsys.readouterr().out


def test_console_without_expired_runs_does_not_request_confirmation(
    tmp_path, monkeypatch, capsys
):
    create_run(tmp_path / "output", NOW)
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=tmp_path / "output"), path)
    commands(monkeypatch, ["cleanup", "help", "exit"])
    cli.run_console(path)
    output = capsys.readouterr().out
    assert "Нет проверенных просроченных папок" in output
    assert "Для подтверждения удаления введите да" not in output
    assert "help - показать справку" in output
