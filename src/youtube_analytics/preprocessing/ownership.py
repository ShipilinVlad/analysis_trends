from datetime import UTC, datetime
from pathlib import Path

from youtube_analytics.errors import StorageError
from youtube_analytics.preprocessing.models import PreprocessingSource
from youtube_analytics.retention import _inspect_run, _is_run_name
from youtube_analytics.settings import resolve_output_dir


def managed_output_dir(source: PreprocessingSource, requested: Path | None) -> Path:
    directory = source.report_path.parent
    if (
        source.report_path.name != "report.json"
        or directory.name != source.run_id
        or not _is_run_name(source.run_id)
    ):
        raise StorageError("Выберите report.json из папки исходного запуска сборщика")
    if not source.comments_path.is_relative_to(directory):
        raise StorageError("Журнал должен находиться внутри папки исходного запуска")
    try:
        _inspect_run(directory, datetime.now(UTC))
    except (OSError, UnicodeError):
        raise StorageError("Не удалось проверить папку исходного запуска") from None
    managed = directory / "preprocessing"
    selected = resolve_output_dir(managed if requested is None else requested)
    if not selected.is_relative_to(managed):
        raise StorageError(
            "Производные файлы должны находиться внутри preprocessing исходного запуска"
        )
    return selected
