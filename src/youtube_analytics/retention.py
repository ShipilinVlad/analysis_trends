import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from re import fullmatch

from pydantic import ValidationError

from youtube_analytics.errors import StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import DATA_RETENTION_PERIOD, RunReport, RunStatus
from youtube_analytics.settings import resolve_output_dir


@dataclass(frozen=True)
class StoredRun:
    directory: Path
    run_id: str
    review_due_at: datetime
    expired: bool
    legacy_retention: bool
    status: RunStatus
    files: tuple[Path, ...]
    directory_identity: tuple[int, int]
    file_states: tuple[tuple[Path, int, int, int, int], ...]


@dataclass(frozen=True)
class RetentionIssue:
    directory: Path
    message: str


@dataclass(frozen=True)
class RetentionScan:
    runs: tuple[StoredRun, ...] = ()
    issues: tuple[RetentionIssue, ...] = ()

    @property
    def expired_runs(self) -> tuple[StoredRun, ...]:
        return tuple(run for run in self.runs if run.expired)


@dataclass(frozen=True)
class CleanupResult:
    deleted: tuple[Path, ...] = ()
    issues: tuple[RetentionIssue, ...] = ()
    interrupted: bool = False


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _reference_time(now: datetime | None) -> datetime:
    now = datetime.now(UTC) if now is None else now
    if now.tzinfo is None or now.utcoffset() is None:
        raise StorageError("Для проверки срока нужна дата с часовым поясом")
    return now.astimezone(UTC)


def _is_run_name(name: str) -> bool:
    return fullmatch(r"[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}", name) is not None


def _walk_error(error: OSError) -> None:
    raise StorageError("Не удалось прочитать файлы папки запуска") from None


def _run_files(directory: Path) -> tuple[Path, ...]:
    result = []
    for current, directories, files in os.walk(
        directory, followlinks=False, onerror=_walk_error
    ):
        for name in (*directories, *files):
            path = Path(current) / name
            if _is_link(path):
                raise StorageError("Папка запуска содержит символические ссылки")
        for name in files:
            path = Path(current) / name
            if not path.is_file():
                raise StorageError("Папка запуска содержит необычный тип файла")
            result.append(path)
    return tuple(sorted(result))


def _inspect_run(directory: Path, now: datetime) -> StoredRun:
    if _is_link(directory):
        raise StorageError("Папка запуска является символической ссылкой")
    report_path = directory / "report.json"
    if _is_link(report_path) or not report_path.is_file():
        raise StorageError("Нет обычного файла report.json")
    try:
        report = RunReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except ValidationError:
        raise StorageError("Некорректный отчёт запуска") from None
    if report.run_id != directory.name:
        raise StorageError("ID отчёта не совпадает с именем папки запуска")
    try:
        deadline = (
            report.retention.review_due_at
            if report.retention is not None
            else report.started_at + DATA_RETENTION_PERIOD
        )
    except OverflowError:
        raise StorageError("Не удалось определить срок проверки данных") from None
    files = _run_files(directory)
    directory_stat = directory.stat(follow_symlinks=False)
    states = []
    for path in files:
        stat = path.stat(follow_symlinks=False)
        states.append((path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return StoredRun(
        directory=directory,
        run_id=report.run_id,
        review_due_at=deadline,
        expired=now >= deadline,
        legacy_retention=report.retention is None,
        status=report.status,
        files=files,
        directory_identity=(directory_stat.st_dev, directory_stat.st_ino),
        file_states=tuple(states),
    )


def scan_retention(output_dir: Path, *, now: datetime | None = None) -> RetentionScan:
    now = _reference_time(now)
    root = resolve_output_dir(output_dir)
    try:
        directories = sorted(root.iterdir())
    except FileNotFoundError:
        return RetentionScan()
    except OSError:
        raise StorageError("Не удалось прочитать папку результатов") from None
    runs = []
    issues = []
    for directory in directories:
        if not _is_run_name(directory.name):
            continue
        try:
            if not directory.is_dir() and not directory.is_symlink():
                continue
            runs.append(_inspect_run(directory, now))
        except StorageError as error:
            issues.append(RetentionIssue(directory=directory, message=str(error)))
        except (OSError, UnicodeError):
            issues.append(
                RetentionIssue(
                    directory=directory, message="Не удалось прочитать папку запуска"
                )
            )
    return RetentionScan(runs=tuple(runs), issues=tuple(issues))


def delete_expired_runs(
    output_dir: Path,
    selected: tuple[StoredRun, ...],
    *,
    now: datetime | None = None,
) -> CleanupResult:
    now = _reference_time(now)
    root = resolve_output_dir(output_dir)
    deleted = []
    issues = []
    seen = set()
    interrupted = False
    try:
        for run in selected:
            if run.directory in seen:
                continue
            seen.add(run.directory)
            try:
                if (
                    not _is_run_name(run.run_id)
                    or run.directory != root / run.run_id
                    or run.directory.parent != root
                ):
                    raise StorageError(
                        "Папка не относится к выбранной папке результатов"
                    )
                fresh = _inspect_run(run.directory, now)
                if not run.expired or not fresh.expired:
                    raise StorageError("Срок хранения папки ещё не истёк")
                if fresh != run:
                    raise StorageError(
                        "Папка изменилась после выбора. Повторите cleanup"
                    )
                with defer_interrupt():
                    shutil.rmtree(run.directory)
                    deleted.append(run.directory)
            except StorageError as error:
                issues.append(
                    RetentionIssue(directory=run.directory, message=str(error))
                )
            except (OSError, UnicodeError):
                issues.append(
                    RetentionIssue(
                        directory=run.directory,
                        message="Не удалось полностью удалить папку. Проверьте оставшиеся файлы",
                    )
                )
    except KeyboardInterrupt:
        interrupted = True
    return CleanupResult(
        deleted=tuple(deleted), issues=tuple(issues), interrupted=interrupted
    )
