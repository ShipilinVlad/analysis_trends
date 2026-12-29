import os
from contextlib import suppress
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from re import fullmatch
from tempfile import NamedTemporaryFile

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from youtube_analytics.errors import SettingsError
from youtube_analytics.models import CollectionSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "runtime" / "settings.json"


class EnvironmentSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    youtube_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="YOUTUBE_API_KEY",
        repr=False,
    )
    vk_access_token: SecretStr | None = Field(
        default=None, validation_alias="VK_ACCESS_TOKEN", repr=False
    )
    comments_postgres_dsn: SecretStr | None = Field(
        default=None, validation_alias="COMMENTS_POSTGRES_DSN", repr=False
    )
    in_docker: bool = Field(default=False, validation_alias="YOUTUBE_ANALYTICS_DOCKER")


def resolve_output_dir(output_dir: Path) -> Path:
    path = output_dir if output_dir.is_absolute() else PROJECT_ROOT / output_dir
    try:
        resolved = path.resolve()
        if resolved.exists() and not resolved.is_dir():
            raise SettingsError("Папка результатов указывает на файл")
        if EnvironmentSettings().in_docker:
            data_root = (PROJECT_ROOT / "data").resolve()
            if not resolved.is_relative_to(data_root):
                raise SettingsError("В Docker выберите /app/data или папку внутри неё")
        return resolved
    except (OSError, ValueError, RuntimeError):
        raise SettingsError("Не удалось определить папку результатов") from None


def load_settings(path: Path | None = None) -> CollectionSettings:
    path = SETTINGS_PATH if path is None else path
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        settings = CollectionSettings()
    except (OSError, UnicodeError):
        raise SettingsError(f"Не удалось прочитать настройки: {path}") from None

    else:
        try:
            settings = CollectionSettings.model_validate_json(content)
        except ValidationError:
            raise SettingsError(f"Некорректный файл настроек: {path}") from None
    resolve_output_dir(settings.output_dir)
    return settings


def save_settings(settings: CollectionSettings, path: Path | None = None) -> None:
    path = SETTINGS_PATH if path is None else path
    try:
        validated = CollectionSettings.model_validate(settings.model_dump())
    except ValidationError:
        raise SettingsError("Не удалось сохранить некорректные настройки") from None
    resolve_output_dir(validated.output_dir)

    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(validated.model_dump_json(indent=2) + "\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
    except OSError:
        raise SettingsError(f"Не удалось сохранить настройки: {path}") from None
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def parse_limit(value: str, current: int | None) -> int | None:
    value = value.strip()
    if not value:
        return current
    if value.casefold() == "all":
        return None
    try:
        limit = int(value)
    except ValueError:
        raise SettingsError("Введите положительное целое число или all") from None
    if limit <= 0:
        raise SettingsError("Введите положительное целое число или all")
    return limit


def _parse_date_bound(
    value: str, current: datetime | None, *, inclusive_end: bool = False
) -> datetime | None:
    value = value.strip()
    if not value:
        return current
    if value.casefold() == "all":
        return None
    if not fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise SettingsError("Введите дату в формате ГГГГ-ММ-ДД или all")
    try:
        bound = datetime.combine(date.fromisoformat(value), time.min, tzinfo=UTC)
        return bound + timedelta(days=1) if inclusive_end else bound
    except (ValueError, OverflowError):
        raise SettingsError(
            "Дата не существует или выходит за допустимый диапазон"
        ) from None


def parse_period(
    start: str,
    end: str,
    current_start: datetime | None,
    current_end: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    parsed_start = _parse_date_bound(start, current_start)
    parsed_end = _parse_date_bound(end, current_end, inclusive_end=True)
    if (
        parsed_start is not None
        and parsed_end is not None
        and parsed_start >= parsed_end
    ):
        raise SettingsError("Начальная дата не должна быть позже конечной")
    return parsed_start, parsed_end
