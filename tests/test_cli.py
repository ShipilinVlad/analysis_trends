import importlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics import cli
from youtube_analytics.cli import run_console
from youtube_analytics.errors import SettingsError
from youtube_analytics.models import CollectionSettings
from youtube_analytics.settings import load_settings, save_settings


def test_console_commands_without_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    commands = iter(
        ["", " HELP ", "unknown", "settings", "", "unknown", "BACK", "exit"]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    path = tmp_path / "settings.json"

    run_console(path)

    output = capsys.readouterr().out
    assert str(path) in output
    assert "Максимум видео на язык: 10" in output
    assert "Максимум комментариев верхнего уровня на видео: 500" in output
    assert "Максимум ответов на комментарий: 100" in output
    assert "Собирать ответы: да" in output
    assert "Неизвестная команда" in output
    assert "Лимит родителей" in output
    assert not path.exists()


def test_settings_show_saved_values_and_inclusive_end_date(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "settings.json"
    save_settings(
        CollectionSettings(
            max_videos_per_language=None,
            include_replies=False,
            video_published_from=datetime(2026, 11, 11, tzinfo=UTC),
            video_published_to=datetime(2026, 11, 12, tzinfo=UTC),
            export_format="csv",
            output_dir=tmp_path / "результаты",
        ),
        path,
    )
    original = path.read_bytes()
    commands = iter(["settings", "back", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    monkeypatch.setenv("YOUTUBE_API_KEY", "secret-test-key")

    run_console(path)

    output = capsys.readouterr().out
    assert "Максимум видео на язык: без лимита" in output
    assert "Собирать ответы: нет" in output
    assert "2026-11-11 - 2026-11-11, включительно по UTC" in output
    assert "Формат экспорта: CSV" in output
    assert str(tmp_path / "результаты") in output
    assert "secret-test-key" not in output
    assert path.read_bytes() == original


def test_corrupted_settings_leave_help_available_and_file_unchanged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"schema_version":', encoding="utf-8")
    original = path.read_bytes()
    commands = iter(["help", "settings", "нет", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    run_console(path)

    output = capsys.readouterr().out
    assert "Некорректный файл настроек" in output
    assert "help - показать справку" in output
    assert path.read_bytes() == original


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
@pytest.mark.parametrize("inside_settings", [False, True])
def test_console_exits_cleanly_when_input_stops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: type[BaseException],
    inside_settings: bool,
) -> None:
    calls = 0

    def read(prompt: str) -> str:
        nonlocal calls
        calls += 1
        if inside_settings and calls == 1:
            return "settings"
        raise error

    monkeypatch.setattr("builtins.input", read)

    run_console(tmp_path / "settings.json")


def test_edits_all_settings_and_restores_them_on_next_launch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "settings.json"
    commands = iter(
        [
            "settings",
            "1",
            "нет",
            "2",
            "all",
            "3",
            "25",
            "4",
            "5",
            "5",
            "viewCount",
            "6",
            "2026-11-11",
            "2026-11-11",
            "7",
            "2026-11-10",
            "all",
            "8",
            "CSV",
            "9",
            "data/проверка",
            "back",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    run_console(path)

    settings = load_settings(path)
    assert settings.include_replies is False
    assert settings.max_videos_per_language is None
    assert settings.max_top_level_comments_per_video == 25
    assert settings.max_replies_per_thread == 5
    assert settings.video_order == "viewCount"
    assert settings.video_published_from == datetime(2026, 11, 11, tzinfo=UTC)
    assert settings.video_published_to == datetime(2026, 11, 12, tzinfo=UTC)
    assert settings.comment_published_from == datetime(2026, 11, 10, tzinfo=UTC)
    assert settings.comment_published_to is None
    assert settings.export_format == "csv"
    assert settings.output_dir == Path("data/проверка")

    capsys.readouterr()
    commands = iter(["settings", "back", "exit"])
    run_console(path)
    assert (
        "Максимум комментариев верхнего уровня на видео: 25" in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "edit",
    [
        ["1", "maybe"],
        ["2", "0"],
        ["3", "-1"],
        ["4", "1.5"],
        ["5", "rating"],
        ["6", "2026-11-12", "2026-11-11"],
        ["7", "wrong", ""],
        ["8", "xlsx"],
        ["1", "back"],
        ["6", "back"],
        ["7", "2026-11-11", "back"],
        ["2", ""],
        ["6", "", ""],
    ],
)
def test_invalid_or_cancelled_edit_does_not_change_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, edit: list[str]
) -> None:
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(), path)
    original = path.read_bytes()
    commands = iter(["settings", *edit, "back", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    run_console(path)

    assert path.read_bytes() == original


def test_failed_save_keeps_active_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(), path)
    original = path.read_bytes()
    commands = iter(["settings", "1", "нет", "1", "", "back", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    def fail(*args, **kwargs) -> None:
        raise SettingsError("Не удалось сохранить настройки")

    monkeypatch.setattr(cli, "save_settings", fail)

    run_console(path)

    output = capsys.readouterr().out
    assert "Не удалось сохранить настройки" in output
    assert "Настройки не изменены." in output
    assert "Настройки сохранены." not in output
    assert path.read_bytes() == original


@pytest.mark.parametrize("edit", [["back"], ["1", "нет", "back"]])
def test_corrupted_file_recovery_requires_explicit_edit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, edit: list[str]
) -> None:
    path = tmp_path / "settings.json"
    original = '{"schema_version":'
    path.write_text(original, encoding="utf-8")
    commands = iter(["settings", "да", *edit, "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    run_console(path)

    if edit == ["back"]:
        assert path.read_text(encoding="utf-8") == original
    else:
        assert load_settings(path).include_replies is False


@pytest.mark.parametrize("available", [True, False])
def test_console_enables_line_editing_when_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, available: bool
) -> None:
    loaded = []

    def import_module(name: str) -> None:
        loaded.append(name)
        if not available:
            raise ImportError(name)

    monkeypatch.setattr("builtins.input", lambda prompt: "exit")
    monkeypatch.setattr(importlib, "import_module", import_module)

    run_console(tmp_path / "settings.json")

    assert loaded == ["readline"]
