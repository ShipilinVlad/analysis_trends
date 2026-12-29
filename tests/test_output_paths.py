from pathlib import Path

import pytest

from youtube_analytics import settings as settings_module
from youtube_analytics.cli import run_console
from youtube_analytics.errors import SettingsError
from youtube_analytics.models import CollectionSettings
from youtube_analytics.settings import load_settings, resolve_output_dir, save_settings


@pytest.fixture
def project_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(settings_module, "PROJECT_ROOT", root)
    monkeypatch.setenv("YOUTUBE_ANALYTICS_DOCKER", "1")
    return root


@pytest.mark.parametrize("relative_path", ["data", "data/exports", "data/проверка"])
def test_container_accepts_paths_inside_data(
    project_root: Path, relative_path: str
) -> None:
    expected = project_root / relative_path

    assert resolve_output_dir(Path(relative_path)) == expected
    assert resolve_output_dir(expected) == expected


@pytest.mark.parametrize("relative_path", ["runtime", "data/../runtime", "data-copy"])
def test_container_rejects_paths_outside_data(
    project_root: Path, relative_path: str
) -> None:
    with pytest.raises(SettingsError, match="В Docker"):
        resolve_output_dir(Path(relative_path))


def test_container_rejects_symlink_outside_data(
    project_root: Path, tmp_path: Path
) -> None:
    (project_root / "data" / "outside").symlink_to(tmp_path, target_is_directory=True)

    with pytest.raises(SettingsError, match="В Docker"):
        resolve_output_dir(Path("data/outside/exports"))


def test_rejected_path_does_not_overwrite_settings(project_root: Path) -> None:
    path = project_root / "runtime" / "settings.json"
    save_settings(CollectionSettings(), path)
    original = path.read_bytes()

    with pytest.raises(SettingsError, match="В Docker"):
        save_settings(CollectionSettings(output_dir=Path("runtime/exports")), path)

    assert path.read_bytes() == original


def test_container_rejects_external_path_from_saved_file(project_root: Path) -> None:
    path = project_root / "settings.json"
    path.write_text('{"output_dir": "runtime/exports"}', encoding="utf-8")

    with pytest.raises(SettingsError, match="В Docker"):
        load_settings(path)


def test_local_path_is_anchored_to_project_not_working_directory(
    monkeypatch: pytest.MonkeyPatch, project_root: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("YOUTUBE_ANALYTICS_DOCKER", "0")
    monkeypatch.chdir(tmp_path)

    assert resolve_output_dir(Path("exports")) == project_root / "exports"
    assert resolve_output_dir(tmp_path / "exports") == tmp_path / "exports"


def test_rejects_file_as_output_directory(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_text("existing file", encoding="utf-8")

    with pytest.raises(SettingsError, match="указывает на файл"):
        resolve_output_dir(path)


def test_rejects_invalid_path() -> None:
    with pytest.raises(SettingsError, match="определить папку"):
        resolve_output_dir(Path("data/\x00"))


def test_container_menu_rejects_external_path_and_saves_valid_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project_root: Path,
) -> None:
    path = project_root / "runtime" / "settings.json"
    commands = iter(
        ["settings", "9", "runtime/exports", "9", "data/проверка", "back", "exit"]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    run_console(path)

    output = capsys.readouterr().out
    assert "В Docker выберите /app/data" in output
    assert "соответствует папке data на компьютере" in output
    assert f"Папка результатов: {project_root / 'data' / 'exports'}" in output
    assert output.count("Настройки сохранены.") == 1
    assert load_settings(path).output_dir == Path("data/проверка")
