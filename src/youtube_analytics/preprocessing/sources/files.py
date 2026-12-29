import csv
import json
import math
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from youtube_analytics.models import NonEmptyString, RunStatus
from youtube_analytics.preprocessing.models import PreprocessingSource
from youtube_analytics.preprocessing.sources.base import (
    FileState,
    SourceReadError,
    SourceRecord,
    file_state,
    register_source,
    source_path,
)
from youtube_analytics.settings import resolve_output_dir

DatasetFormat = Literal["csv", "json"]
DATASETS_DIR = Path("data/datasets")
_FORMATS: dict[str, DatasetFormat] = {
    ".csv": "csv",
    ".tsv": "csv",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
}
_INVALID_ID = re.compile(r"[^A-Za-z0-9_.-]+")


class DatasetColumns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: NonEmptyString
    record_id: NonEmptyString | None = None
    group_id: NonEmptyString | None = None
    parent_id: NonEmptyString | None = None
    published_at: NonEmptyString | None = None
    label: NonEmptyString | None = None


def dataset_format(path: Path) -> DatasetFormat:
    try:
        return _FORMATS[path.suffix.casefold()]
    except KeyError:
        raise SourceReadError("invalid_dataset_file") from None


def dataset_name(path: Path) -> str:
    name = _INVALID_ID.sub("-", path.stem).strip("-.")
    return name[:64] or "dataset"


def _rows(path: Path, columns: set[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    suffix = path.suffix.casefold()
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            if suffix in (".csv", ".tsv"):
                reader = csv.DictReader(
                    file, delimiter="\t" if suffix == ".tsv" else ","
                )
                if not reader.fieldnames or not columns <= set(reader.fieldnames):
                    raise SourceReadError("invalid_dataset_file") from None
                for row in reader:
                    if None in row:
                        raise SourceReadError(
                            "invalid_source_record", reader.line_num
                        ) from None
                    yield reader.line_num, row
            elif suffix == ".json":
                rows = json.load(file)
                if not isinstance(rows, list):
                    raise SourceReadError("invalid_dataset_file") from None
                yield from enumerate(rows, start=1)
            else:
                for number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        yield number, json.loads(line)
                    except ValueError:
                        raise SourceReadError("invalid_source_record", number) from None
    except (csv.Error, OSError, UnicodeError, ValueError, RecursionError):
        raise SourceReadError("invalid_dataset_file") from None


def _text_value(value: object, number: int, *, required: bool = False) -> str | None:
    if isinstance(value, bool):
        raise SourceReadError("invalid_source_record", number) from None
    if isinstance(value, int | float):
        if isinstance(value, float) and not math.isfinite(value):
            raise SourceReadError("invalid_source_record", number) from None
        return str(value)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise SourceReadError("invalid_source_record", number) from None
        return None
    if not isinstance(value, str):
        raise SourceReadError("invalid_source_record", number) from None
    return value.strip()


def _date_value(value: object, number: int) -> datetime | None:
    text = _text_value(value, number)
    if text is None:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise SourceReadError("invalid_source_record", number) from None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class DatasetSource:
    def __init__(
        self, path: Path, columns: DatasetColumns, source_format: DatasetFormat
    ) -> None:
        self.columns = columns
        self.source_type = source_format
        self.group_id = dataset_name(path)
        self._path = path
        self._state: FileState = file_state(path, "invalid_dataset_file")
        count = sum(1 for _ in self._read())
        self.verify_unchanged()
        now = datetime.now(UTC)
        self.source = PreprocessingSource(
            source_type=source_format,
            run_id=f"dataset_{self.group_id}",
            report_path=None,
            report_schema_version=None,
            comments_path=path,
            status=RunStatus.COMPLETED,
            started_at=now,
            finished_at=now,
            saved_comments=count,
            invalid_records=0,
            data_errors=False,
        )

    def titles(self) -> tuple[str, ...]:
        return ()

    def verify_unchanged(self) -> None:
        if file_state(self._path, "source_changed") != self._state:
            raise SourceReadError("source_changed") from None

    def _record(self, number: int, row: object) -> SourceRecord:
        if not isinstance(row, dict):
            raise SourceReadError("invalid_source_record", number) from None
        columns = self.columns
        if columns.text not in row or not isinstance(row[columns.text], str):
            raise SourceReadError("invalid_source_record", number) from None

        def value(column: str | None, *, required: bool = False) -> str | None:
            if column is None:
                return None
            if column not in row and required:
                raise SourceReadError("invalid_source_record", number) from None
            return _text_value(row.get(column), number, required=required)

        try:
            return SourceRecord(
                record_id=value(columns.record_id, required=True)
                if columns.record_id is not None
                else f"row-{number}",
                group_id=value(columns.group_id, required=True)
                if columns.group_id is not None
                else self.group_id,
                parent_id=value(columns.parent_id),
                text=row[columns.text],
                published_at=None
                if columns.published_at is None
                else _date_value(row.get(columns.published_at), number),
                label=value(columns.label),
            )
        except ValidationError:
            raise SourceReadError("invalid_source_record", number) from None

    def _read(self) -> Iterator[SourceRecord]:
        needed = {
            column
            for column in self.columns.model_dump().values()
            if column is not None
        }
        for number, row in _rows(self._path, needed):
            yield self._record(number, row)

    def iter_records(self) -> Iterator[SourceRecord]:
        self.verify_unchanged()
        count = 0
        for record in self._read():
            count += 1
            if count > self.source.saved_comments:
                self.verify_unchanged()
                raise SourceReadError("source_count_mismatch") from None
            yield record
        self.verify_unchanged()
        if count != self.source.saved_comments:
            raise SourceReadError("source_count_mismatch") from None

    def output_dir(self, requested: Path | None) -> Path:
        if requested is None:
            requested = DATASETS_DIR / self.source.run_id / "preprocessing"
        return resolve_output_dir(requested)


def open_dataset(
    path: Path,
    columns: DatasetColumns,
    source_format: DatasetFormat | None = None,
) -> DatasetSource:
    path = source_path(Path(path), "invalid_dataset_file")
    detected = dataset_format(path)
    if source_format is not None and source_format != detected:
        raise SourceReadError("invalid_dataset_file") from None
    return DatasetSource(path, columns, detected)


@register_source("csv")
def open_csv_dataset(path: Path, columns: DatasetColumns) -> DatasetSource:
    return open_dataset(path, columns, "csv")


@register_source("json")
def open_json_dataset(path: Path, columns: DatasetColumns) -> DatasetSource:
    return open_dataset(path, columns, "json")
