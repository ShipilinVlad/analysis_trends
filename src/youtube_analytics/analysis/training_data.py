import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from youtube_analytics.analysis.adapters import SentimentLabel
from youtube_analytics.analysis.evaluation import LABEL_ALIASES, SKIP_LABELS
from youtube_analytics.analysis.labels import LabelEntry
from youtube_analytics.errors import ParserError
from youtube_analytics.preprocessing.models import PreparedComment, PreprocessingReport

Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
SPLIT_BOUNDS = (70, 85)


class TrainingDataError(ParserError):
    pass


@dataclass(frozen=True)
class TrainingExample:
    comment_id: str
    source_run_id: str
    text: str
    language: str | None
    label: SentimentLabel
    label_source: Literal["store", "dataset"]
    split: Split


@dataclass
class TrainingData:
    examples: list[TrainingExample]
    counters: Counter[str] = field(default_factory=Counter)
    sources: dict[str, str] = field(default_factory=dict)
    review_due_at: datetime | None = None

    def subset(self, split: Split) -> list[TrainingExample]:
        return [example for example in self.examples if example.split == split]


def text_key(text: str) -> str:
    return " ".join(text.casefold().split())


def split_of(text: str) -> Split:
    digest = hashlib.sha256(text_key(text).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < SPLIT_BOUNDS[0]:
        return "train"
    if bucket < SPLIT_BOUNDS[1]:
        return "validation"
    return "test"


def _read_report(path: Path) -> tuple[PreprocessingReport, Path]:
    try:
        path = Path(path).resolve(strict=True)
        report = PreprocessingReport.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError, RuntimeError):
        raise TrainingDataError(
            f"Не удалось прочитать {path.name}. Если он создан другой версией программы, повторите process-export"
        ) from None
    return report, path.parent / "prepared_comments.jsonl"


def _iter_prepared(journal: Path) -> Iterator[PreparedComment]:
    try:
        with journal.open("rb") as file:
            for number, line in enumerate(file, start=1):
                try:
                    yield PreparedComment.model_validate_json(line)
                except ValidationError:
                    raise TrainingDataError(
                        f"Некорректная запись {journal.name}. Строка: {number}"
                    ) from None
    except OSError:
        raise TrainingDataError(f"Не удалось прочитать {journal}") from None


def collect_examples(
    reports: Iterable[Path],
    *,
    labels: Mapping[str, LabelEntry] | None = None,
    annotators: Iterable[str] | None = None,
    use_dataset_labels: bool = True,
    label_mapping: Mapping[str, SentimentLabel] | None = None,
) -> TrainingData:
    allowed = None if annotators is None else frozenset(annotators)
    mapping = {**LABEL_ALIASES, **dict(label_mapping or {})}
    data = TrainingData(examples=[])
    seen: dict[str, SentimentLabel] = {}
    seen_ids: set[tuple[str, str]] = set()
    for report_path in reports:
        report, journal = _read_report(report_path)
        data.sources[report.source.run_id] = report.source.source_type
        if report.retention is not None:
            due = report.retention.review_due_at
            data.review_due_at = (
                due if data.review_due_at is None else min(data.review_due_at, due)
            )
        for item in _iter_prepared(journal):
            if item.sentiment_decision != "included" or item.masked_text is None:
                continue
            identity = (item.source_run_id, item.comment_id)
            if identity in seen_ids:
                continue
            seen_ids.add(identity)
            data.counters["records"] += 1
            entry = None if labels is None else labels.get(item.comment_id)
            if entry is not None and (allowed is None or entry.annotator in allowed):
                raw, source = entry.label, "store"
            elif use_dataset_labels and item.dataset_label is not None:
                raw, source = item.dataset_label, "dataset"
            else:
                data.counters["unlabeled"] += 1
                continue
            key = raw.strip().casefold()
            if key in SKIP_LABELS:
                data.counters["skipped"] += 1
                continue
            label = mapping.get(key)
            if label is None:
                data.counters["unmapped"] += 1
                continue
            normalized = text_key(item.masked_text)
            if normalized in seen:
                data.counters["duplicates"] += 1
                if seen[normalized] != label:
                    data.counters["conflicts"] += 1
                continue
            seen[normalized] = label
            data.counters["examples"] += 1
            data.examples.append(
                TrainingExample(
                    comment_id=item.comment_id,
                    source_run_id=item.source_run_id,
                    text=item.masked_text,
                    language=item.language,
                    label=label,
                    label_source=source,
                    split=split_of(item.masked_text),
                )
            )
    if not data.examples:
        raise TrainingDataError("Нет размеченных примеров для обучения")
    return data
