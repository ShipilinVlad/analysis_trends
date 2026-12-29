from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics import settings as settings_module
from youtube_analytics.errors import SettingsError
from youtube_analytics.models import CollectionSettings
from youtube_analytics.settings import EnvironmentSettings, load_settings, save_settings


@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_empty_key_is_optional(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("YOUTUBE_API_KEY", value)

    settings = EnvironmentSettings(_env_file=None)

    assert settings.youtube_api_key is None


def test_loads_key_from_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=file-test-key\n", encoding="utf-8")

    settings = EnvironmentSettings(_env_file=env_file)

    assert settings.youtube_api_key is not None
    assert settings.youtube_api_key.get_secret_value() == "file-test-key"


def test_environment_overrides_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=file-test-key\n", encoding="utf-8")
    monkeypatch.setenv("YOUTUBE_API_KEY", "environment-test-key")

    settings = EnvironmentSettings(_env_file=env_file)

    assert settings.youtube_api_key is not None
    assert settings.youtube_api_key.get_secret_value() == "environment-test-key"


def test_key_is_hidden_in_representation_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("YOUTUBE_API_KEY", "secret-test-key")

    settings = EnvironmentSettings(_env_file=None)

    assert "secret-test-key" not in repr(settings)
    assert "secret-test-key" not in str(settings)
    assert "secret-test-key" not in settings.model_dump_json()


def test_missing_settings_use_defaults_without_creating_file(tmp_path: Path) -> None:
    path = tmp_path / "runtime" / "settings.json"

    assert load_settings(path) == CollectionSettings()
    assert not path.exists()


def test_save_and_reload_settings(tmp_path: Path) -> None:
    path = tmp_path / "runtime" / "settings.json"
    settings = CollectionSettings(
        max_videos_per_language=None,
        include_replies=False,
        video_published_from=datetime(2026, 11, 11, tzinfo=UTC),
        export_format="csv",
        output_dir=Path("data/exports/проверка"),
    )

    save_settings(settings, path)

    assert load_settings(path) == settings
    assert "проверка" in path.read_text(encoding="utf-8")
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    "content",
    [
        b'{"schema_version":',
        b'{"schema_version": 2}',
        b'{"max_videos_per_language": 0}',
        b'{"youtube_api_key": "secret-test-key"}',
        b"\xff",
    ],
)
def test_invalid_file_is_not_overwritten(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(content)

    with pytest.raises(SettingsError) as error:
        load_settings(path)

    assert "secret-test-key" not in str(error.value)
    assert path.read_bytes() == content


def test_read_error_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="Не удалось прочитать"):
        load_settings(tmp_path)


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_failed_save_preserves_previous_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, operation: str
) -> None:
    path = tmp_path / "settings.json"
    previous = CollectionSettings()
    save_settings(previous, path)
    original = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("test failure")

    if operation == "fsync":
        monkeypatch.setattr(settings_module.os, "fsync", fail)
    else:
        monkeypatch.setattr(Path, "replace", fail)

    with pytest.raises(SettingsError, match="Не удалось сохранить"):
        save_settings(CollectionSettings(include_replies=False), path)

    assert path.read_bytes() == original
    assert load_settings(path) == previous
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_settings_are_not_saved(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    save_settings(CollectionSettings(), path)
    original = path.read_bytes()
    invalid = CollectionSettings().model_copy(update={"max_videos_per_language": 0})

    with pytest.raises(SettingsError, match="некорректные настройки"):
        save_settings(invalid, path)

    assert path.read_bytes() == original


def test_save_reports_invalid_parent_path(tmp_path: Path) -> None:
    parent = tmp_path / "runtime"
    parent.write_text("existing file", encoding="utf-8")

    with pytest.raises(SettingsError, match="Не удалось сохранить"):
        save_settings(CollectionSettings(), parent / "settings.json")

    assert parent.read_text(encoding="utf-8") == "existing file"


def test_default_path_does_not_depend_on_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "project" / "runtime" / "settings.json"
    monkeypatch.setattr(settings_module, "SETTINGS_PATH", path)
    working_dir = tmp_path / "elsewhere"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)

    settings = CollectionSettings(include_replies=False)
    save_settings(settings)

    assert load_settings() == settings
    assert path.exists()
    assert not (working_dir / "runtime").exists()
