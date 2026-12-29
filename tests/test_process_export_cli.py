from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from youtube_analytics import cli
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import PreparedComment, PreprocessingReport
from youtube_analytics.settings import save_settings
from youtube_analytics.storage import RunStorage


@pytest.fixture
def source(tmp_path, monkeypatch):
    storage = RunStorage.create(
        CollectionSettings(output_dir=tmp_path / "source with spaces")
    )
    timestamp = datetime.now(UTC)
    storage.append_comments(
        [
            CommentRecord(
                comment_id="comment",
                video_id="video",
                text="Не согласен! 😀 contact@example.com",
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
                "finished_at": storage.report.started_at + timedelta(seconds=1),
            }
        )
    )
    key_client = Mock(side_effect=AssertionError("API must not be used"))
    monkeypatch.setattr(cli, "YouTubeClient", key_client)
    return storage


def commands(monkeypatch, values):
    answers = iter(values)

    def read(prompt):
        value = next(answers)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)


def test_command_processes_without_key_and_returns_to_prompt(
    tmp_path, source, monkeypatch, capsys
):
    settings_path = tmp_path / "settings.json"
    save_settings(
        CollectionSettings(output_dir=tmp_path / "console-output"), settings_path
    )
    before = {path: path.read_bytes() for path in source.directory.iterdir()}
    commands(
        monkeypatch, ["process-export", "", str(source.report_path), "", "help", "exit"]
    )
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Нужен путь к report.json" in output
    assert "Предобработка завершена." in output
    assert "Индексирование: 1/1" in output
    assert "Подготовка: 1/1" in output
    assert "Для тем: включено" in output
    assert "Для тональности: включено" in output
    assert "help - показать справку" in output
    assert "contact@example.com" not in output
    assert {path: path.read_bytes() for path in before} == before
    path = next(
        (source.directory / "preprocessing").glob("*/preprocessing_report.json")
    )
    report = PreprocessingReport.model_validate_json(path.read_text())
    row = PreparedComment.model_validate_json(
        report.files["prepared_comments"].read_text()
    )
    assert row.masked_text == "Не согласен! 😀 [EMAIL]"


@pytest.mark.parametrize(
    "values",
    [["back"], ["report", "back"], ["report", KeyboardInterrupt()], [EOFError()]],
)
def test_cancel_creates_no_output(tmp_path, source, monkeypatch, capsys, values):
    answers = [
        str(source.report_path) if value == "report" else value for value in values
    ]
    commands(monkeypatch, ["process-export", *answers, "help", "exit"])
    cli.run_console(tmp_path / "settings.json")
    assert not (source.directory / "preprocessing").exists()
    output = capsys.readouterr().out
    assert "Предобработка отменена" in output
    assert "help - показать справку" in output


def test_bad_collection_settings_do_not_block_independent_processing(
    tmp_path, source, monkeypatch, capsys
):
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("invalid")
    commands(monkeypatch, ["process-export", str(source.report_path), "", "exit"])
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Некорректный файл настроек" in output
    assert "Предобработка завершена." in output
    assert settings_path.read_text() == "invalid"


def test_explicit_source_journal_path_is_supported(
    tmp_path, source, monkeypatch, capsys
):
    moved = source.directory / "copied journal.jsonl"
    source.journal_path.rename(moved)
    commands(
        monkeypatch, ["process-export", str(source.report_path), str(moved), "exit"]
    )
    cli.run_console(tmp_path / "settings.json")
    assert "Предобработка завершена." in capsys.readouterr().out


def test_invalid_source_reports_safe_error_and_keeps_console_available(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "report.json"
    path.write_text('{"private-key":')
    commands(monkeypatch, ["process-export", str(path), "", "help", "exit"])
    cli.run_console(tmp_path / "settings.json")
    output = capsys.readouterr().out
    assert "Не удалось прочитать корректный report.json" in output
    assert "private-key" not in output
    assert "help - показать справку" in output


def test_public_names_menu_edits_list_used_by_preprocessing(
    tmp_path, source, monkeypatch, capsys
):
    settings_path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=tmp_path / "out"), settings_path)
    commands(
        monkeypatch,
        [
            "public-names",
            "Мадара",
            "+Мадара Учиха",
            "+  наруто ",
            "+Наруто",
            "+" + "x" * 101,
            "-Иван",
            "-мадара учиха",
            "back",
            "process-export",
            str(source.report_path),
            "",
            "exit",
        ],
    )
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Начните ввод с + или -" in output
    assert "Имя уже есть в списке." in output
    assert "не длиннее 100 символов" in output
    assert "Такого имени нет в списке." in output
    assert "Имён в списке: 2: Мадара Учиха, наруто" in output
    stored = CollectionSettings.model_validate_json(settings_path.read_text())
    assert stored.public_names == ("наруто",)
    path = next(
        (source.directory / "preprocessing").glob("*/preprocessing_report.json")
    )
    report = PreprocessingReport.model_validate_json(path.read_text())
    assert report.settings.public_names == ("наруто",)


def test_unreadable_settings_fall_back_to_masking_all_names(
    tmp_path, source, monkeypatch, capsys
):
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("invalid")
    commands(
        monkeypatch,
        ["public-names", "process-export", str(source.report_path), "", "exit"],
    )
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "все найденные имена будут скрыты" in output
    assert "Предобработка завершена." in output
    assert settings_path.read_text() == "invalid"


def test_public_names_menu_sets_frequency_threshold(tmp_path, monkeypatch, capsys):
    settings_path = tmp_path / "settings.json"
    save_settings(CollectionSettings(output_dir=tmp_path / "out"), settings_path)
    commands(
        monkeypatch,
        [
            "public-names",
            "частые x",
            "частые 5 0",
            "частые 0",
            "частые 5 2",
            "частые 3",
            "back",
            "exit",
        ],
    )
    cli.run_console(settings_path)
    output = capsys.readouterr().out
    assert "Частые имена: от 3 комментариев под 1 видео." in output
    assert "Частые имена: выключено." in output
    assert output.count("Введите: частые N M") == 2
    assert "Частые имена: от 5 комментариев под 2 видео." in output
    stored = CollectionSettings.model_validate_json(settings_path.read_text())
    assert (stored.frequent_names_min_comments, stored.frequent_names_min_videos) == (
        3,
        2,
    )
