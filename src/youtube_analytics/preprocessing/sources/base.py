import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Literal, Protocol, runtime_checkable

from comment_sources.contracts import SourceRecord
from youtube_analytics.errors import ParserError
from youtube_analytics.preprocessing.models import (
    PreprocessingIssue,
    PreprocessingSource,
)

SourceErrorCode = Literal[
    "invalid_dataset_file",
    "invalid_source_report",
    "invalid_source_record",
    "source_changed",
    "source_count_mismatch",
]
_MESSAGES = {
    "invalid_dataset_file": "Не удалось прочитать файл набора или найти нужные колонки",
    "invalid_source_report": "Не удалось прочитать корректный report.json источника",
    "invalid_source_record": "Некорректная или незавершённая запись журнала источника",
    "source_changed": "Файлы источника изменились во время обработки",
    "source_count_mismatch": "Число записей журнала не совпадает с отчётом источника",
}


class SourceReadError(ParserError):
    def __init__(self, code: SourceErrorCode, line_number: int | None = None) -> None:
        self.issue = PreprocessingIssue(
            stage="source", code=code, line_number=line_number
        )
        message = _MESSAGES[code]
        if line_number is not None:
            message = f"{message}. Строка: {line_number}"
        super().__init__(message)


@dataclass(frozen=True)
class FileState:
    device: int
    inode: int
    size: int
    modified_ns: int

    @classmethod
    def from_stat(cls, stat: os.stat_result, code: SourceErrorCode) -> "FileState":
        if not S_ISREG(stat.st_mode):
            raise SourceReadError(code) from None
        return cls(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def file_state(path: Path, code: SourceErrorCode) -> FileState:
    try:
        return FileState.from_stat(path.stat(), code)
    except OSError:
        raise SourceReadError(code) from None


def source_path(path: Path, code: SourceErrorCode) -> Path:
    try:
        return path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise SourceReadError(code) from None


@runtime_checkable
class SourceAdapter(Protocol):
    @property
    def source_type(self) -> str: ...

    @property
    def source(self) -> PreprocessingSource: ...

    def iter_records(self) -> Iterator[SourceRecord]: ...

    def titles(self) -> tuple[str, ...]: ...

    def verify_unchanged(self) -> None: ...

    def output_dir(self, requested: Path | None) -> Path: ...


SourceOpener = Callable[..., SourceAdapter]
_OPENERS: dict[str, SourceOpener] = {}


def register_source(source_type: str) -> Callable[[SourceOpener], SourceOpener]:
    def register(opener: SourceOpener) -> SourceOpener:
        if source_type in _OPENERS:
            raise ValueError(f"Тип источника {source_type} уже зарегистрирован")
        _OPENERS[source_type] = opener
        return opener

    return register


def source_types() -> tuple[str, ...]:
    return tuple(_OPENERS)


def open_source(source_type: str, /, **options: object) -> SourceAdapter:
    try:
        opener = _OPENERS[source_type]
    except KeyError:
        raise ParserError(f"Неизвестный тип источника: {source_type}") from None
    return opener(**options)
