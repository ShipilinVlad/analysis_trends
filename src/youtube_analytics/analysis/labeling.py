import csv
import io
import os
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from youtube_analytics.analysis.labels import load_labels
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.preprocessing.models import PreparedComment, PreprocessingReport
from youtube_analytics.settings import resolve_output_dir

TASKS_DIR = Path("data/labeling/tasks")
TASK_FIELDS = ("comment_id", "run_id", "language", "text", "label", "annotator")


class LabelingError(ParserError):
    pass


@dataclass(frozen=True)
class LabelingTask:
    path: Path
    counts: dict[str, int]
    available: dict[str, int]
    review_due_at: datetime | None


def parse_quotas(value: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for part in value.split(","):
        if not part.strip():
            continue
        language, separator, amount = part.partition("=")
        language = language.strip().casefold()
        try:
            count = int(amount)
        except ValueError:
            count = -1
        if not separator or len(language) != 2 or not language.isalpha() or count < 1:
            raise LabelingError("Квоты пишутся так: ru=200,en=200")
        quotas[language] = count
    if not quotas:
        raise LabelingError("Нужна хотя бы одна квота, например ru=200")
    return quotas


def _read_report(path: Path) -> tuple[PreprocessingReport, Path]:
    try:
        path = Path(path).resolve(strict=True)
        report = PreprocessingReport.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError, RuntimeError):
        raise LabelingError(
            f"Не удалось прочитать {path.name}. Если он создан другой версией программы, повторите process-export"
        ) from None
    return report, path.parent / "prepared_comments.jsonl"


def _candidates(
    reports: Iterable[Path], quotas: Mapping[str, int], labeled: set[str]
) -> tuple[list[PreparedComment], datetime | None]:
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    result: list[PreparedComment] = []
    deadline: datetime | None = None
    for report_path in reports:
        report, journal = _read_report(report_path)
        if report.retention is not None:
            due = report.retention.review_due_at
            deadline = due if deadline is None else min(deadline, due)
        try:
            with journal.open("rb") as file:
                for number, line in enumerate(file, start=1):
                    try:
                        item = PreparedComment.model_validate_json(line)
                    except ValidationError:
                        raise LabelingError(
                            f"Некорректная запись {journal.name}. Строка: {number}"
                        ) from None
                    if (
                        item.sentiment_decision != "included"
                        or item.language not in quotas
                        or item.comment_id in labeled
                        or item.comment_id in seen_ids
                    ):
                        continue
                    key = " ".join(item.masked_text.casefold().split())
                    if key in seen_texts:
                        continue
                    seen_ids.add(item.comment_id)
                    seen_texts.add(key)
                    result.append(item)
        except OSError:
            raise LabelingError(f"Не удалось прочитать {journal}") from None
    return result, deadline


def export_labeling_task(
    reports: Iterable[Path],
    quotas: Mapping[str, int],
    *,
    per_video: int = 40,
    seed: int | None = None,
    output_dir: Path | None = None,
    store: Path | None = None,
) -> LabelingTask:
    if per_video < 1:
        raise LabelingError("Лимит на видео должен быть положительным")
    candidates, deadline = _candidates(reports, quotas, set(load_labels(store)))
    random.Random(seed).shuffle(candidates)
    chosen: list[PreparedComment] = []
    counts: Counter[str] = Counter()
    per_group: Counter[tuple[str, str]] = Counter()
    available = Counter(item.language for item in candidates)
    for item in candidates:
        language = item.language
        if counts[language] >= quotas[language]:
            continue
        if per_group[(language, item.video_id)] >= per_video:
            continue
        per_group[(language, item.video_id)] += 1
        counts[language] += 1
        chosen.append(item)
    if not chosen:
        raise LabelingError("Нет новых комментариев для разметки")
    chosen.sort(key=lambda item: (list(quotas).index(item.language),))
    created = datetime.now(UTC)
    directory = resolve_output_dir(TASKS_DIR if output_dir is None else output_dir)
    path = directory / f"task_{created.strftime('%Y%m%dT%H%M%SZ')}.csv"
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(TASK_FIELDS)
    for item in chosen:
        writer.writerow(
            [
                item.comment_id,
                item.source_run_id,
                item.language,
                item.masked_text,
                "",
                "",
            ]
        )
    temporary = directory / f".{path.name}.tmp"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise LabelingError("Файл задания с таким временем уже существует")
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            file.write(output.getvalue())
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except OSError:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise StorageError("Не удалось сохранить файл для разметки") from None
    return LabelingTask(
        path=path,
        counts=dict(counts),
        available=dict(available),
        review_due_at=deadline,
    )
