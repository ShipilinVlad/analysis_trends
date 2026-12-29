import csv
import io
import os
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from youtube_analytics.analysis.evaluation import LABEL_ALIASES, SKIP_LABELS
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.models import Identifier, NonEmptyString, UtcDatetime
from youtube_analytics.preprocessing.adapters import LanguageCode
from youtube_analytics.settings import resolve_output_dir

GoldLabel = Literal["negative", "neutral", "positive", "skip"]
LABELS_PATH = Path("data/labeling/labels.csv")
LABEL_FIELDS = ("comment_id", "label", "annotator", "language", "labeled_at")


class LabelsError(ParserError):
    pass


class LabelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comment_id: Identifier
    label: GoldLabel
    annotator: NonEmptyString
    language: LanguageCode | None = None
    labeled_at: UtcDatetime


@dataclass(frozen=True)
class ImportResult:
    added: int
    updated: int
    unchanged: int
    empty: int
    entries: int


def normalize_label(value: str) -> GoldLabel | None:
    key = value.strip().casefold()
    if key in SKIP_LABELS:
        return "skip"
    return LABEL_ALIASES.get(key)


def labels_path(path: Path | None = None) -> Path:
    return (
        resolve_output_dir(LABELS_PATH.parent) / LABELS_PATH.name
        if path is None
        else path
    )


def load_labels(path: Path | None = None) -> dict[str, LabelEntry]:
    path = labels_path(path)
    if not path.exists():
        return {}
    entries: dict[str, LabelEntry] = {}
    try:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != LABEL_FIELDS:
                raise LabelsError("Некорректный заголовок хранилища разметки")
            for row in reader:
                try:
                    entry = LabelEntry.model_validate(
                        row | {"language": row["language"] or None}
                    )
                except ValidationError:
                    raise LabelsError(
                        f"Некорректная запись хранилища разметки. Строка: {reader.line_num}"
                    ) from None
                if entry.comment_id in entries:
                    raise LabelsError(
                        f"Повтор комментария в хранилище разметки. Строка: {reader.line_num}"
                    )
                entries[entry.comment_id] = entry
    except (OSError, UnicodeError, csv.Error):
        raise LabelsError("Не удалось прочитать хранилище разметки") from None
    return entries


def save_labels(entries: Mapping[str, LabelEntry], path: Path | None = None) -> Path:
    path = labels_path(path)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(LABEL_FIELDS)
    for entry in sorted(entries.values(), key=lambda item: item.comment_id):
        writer.writerow(
            [
                entry.comment_id,
                entry.label,
                entry.annotator,
                entry.language or "",
                entry.labeled_at.isoformat(),
            ]
        )
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8", newline="") as file:
            file.write(output.getvalue())
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except OSError:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise StorageError("Не удалось сохранить хранилище разметки") from None
    return path


def read_labeled_file(
    path: Path, default_annotator: str
) -> tuple[list[LabelEntry], int]:
    now = datetime.now(UTC)
    entries: list[LabelEntry] = []
    empty = 0
    problems: list[str] = []
    seen: set[str] = set()
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fields = set(reader.fieldnames or ())
            if not {"comment_id", "label"} <= fields:
                raise LabelsError("В файле нужны колонки comment_id и label")
            for row in reader:
                raw = (row.get("label") or "").strip()
                if not raw:
                    empty += 1
                    continue
                label = normalize_label(raw)
                annotator = (row.get("annotator") or "").strip() or default_annotator
                language = (row.get("language") or "").strip() or None
                comment_id = (row.get("comment_id") or "").strip()
                if label is None:
                    problems.append(f"строка {reader.line_num}: метка «{raw}»")
                    continue
                if comment_id in seen:
                    problems.append(f"строка {reader.line_num}: повтор комментария")
                    continue
                try:
                    entries.append(
                        LabelEntry(
                            comment_id=comment_id,
                            label=label,
                            annotator=annotator,
                            language=language,
                            labeled_at=now,
                        )
                    )
                except ValidationError:
                    problems.append(f"строка {reader.line_num}: некорректные поля")
                    continue
                seen.add(comment_id)
    except (OSError, UnicodeError, csv.Error):
        raise LabelsError("Не удалось прочитать размеченный файл") from None
    if problems:
        shown = "; ".join(problems[:10])
        more = f" и ещё {len(problems) - 10}" if len(problems) > 10 else ""
        raise LabelsError(f"Файл не импортирован, исправьте: {shown}{more}")
    return entries, empty


def import_labels(
    source: Path,
    *,
    default_annotator: str = "user",
    store: Path | None = None,
) -> ImportResult:
    entries, empty = read_labeled_file(source, default_annotator)
    current = load_labels(store)
    added = updated = unchanged = 0
    for entry in entries:
        previous = current.get(entry.comment_id)
        if previous is None:
            added += 1
        elif (previous.label, previous.annotator) == (entry.label, entry.annotator):
            unchanged += 1
            continue
        else:
            updated += 1
        current[entry.comment_id] = entry
    if added or updated:
        save_labels(current, store)
    return ImportResult(
        added=added,
        updated=updated,
        unchanged=unchanged,
        empty=empty,
        entries=len(current),
    )


def label_counts(entries: Iterable[LabelEntry]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for entry in entries:
        key = (entry.language or "-", entry.label)
        counts[key] = counts.get(key, 0) + 1
    return counts
