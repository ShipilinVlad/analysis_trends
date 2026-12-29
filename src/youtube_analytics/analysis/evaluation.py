import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from youtube_analytics.analysis.adapters import SENTIMENT_LABELS, SentimentLabel
from youtube_analytics.analysis.models import (
    SentimentRecord,
    SentimentReport,
    language_group,
)
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.models import Count, Identifier, NonEmptyString, UtcDatetime

LABEL_ALIASES: dict[str, SentimentLabel] = {
    "negative": "negative",
    "neg": "negative",
    "негатив": "negative",
    "negativ": "negative",
    "neutral": "neutral",
    "neautral": "neutral",
    "neu": "neutral",
    "нейтрально": "neutral",
    "positive": "positive",
    "pos": "positive",
    "позитив": "positive",
    "positiv": "positive",
}
SKIP_LABELS = frozenset({"skip", "пропуск"})


class EvaluationError(ParserError):
    pass


class _EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ClassMetrics(_EvaluationRecord):
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    support: Count


class Metrics(_EvaluationRecord):
    support: Count
    accuracy: float = Field(ge=0, le=1)
    macro_f1: float = Field(ge=0, le=1)
    classes: dict[SentimentLabel, ClassMetrics]
    confusion: dict[SentimentLabel, dict[SentimentLabel, Count]]

    @model_validator(mode="after")
    def validate_confusion(self) -> Self:
        if sum(sum(row.values()) for row in self.confusion.values()) != self.support:
            raise ValueError("Матрица ошибок должна совпадать с числом примеров")
        return self


class EvaluationCounters(_EvaluationRecord):
    records: Count = 0
    unlabeled: Count = 0
    skipped: Count = 0
    unmapped: Count = 0
    evaluated: Count = 0
    unmapped_labels: dict[str, Count] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if (
            self.unlabeled + self.skipped + self.unmapped + self.evaluated
            != self.records
        ):
            raise ValueError("Каждая запись оценена или исключена по причине")
        if sum(self.unmapped_labels.values()) != self.unmapped:
            raise ValueError("Счётчик неизвестных меток не совпадает")
        return self


class EvaluationReport(_EvaluationRecord):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    evaluation_id: Identifier
    sentiment_report: Path
    analysis_id: Identifier
    model_id: NonEmptyString
    created_at: UtcDatetime
    label_source: Literal["dataset", "store"] = "dataset"
    annotators: tuple[NonEmptyString, ...] | None = None
    label_mapping: dict[str, SentimentLabel]
    counters: EvaluationCounters
    overall: Metrics | None
    groups: dict[str, Metrics] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_metrics(self) -> Self:
        if (self.overall is None) != (self.counters.evaluated == 0):
            raise ValueError("Метрики есть только при оценённых примерах")
        if self.overall is not None and self.overall.support != self.counters.evaluated:
            raise ValueError("Метрики должны покрывать все оценённые примеры")
        return self


def parse_label_mapping(value: str) -> dict[str, SentimentLabel]:
    mapping: dict[str, SentimentLabel] = {}
    for part in value.split(","):
        if not part.strip():
            continue
        source, separator, target = part.partition("=")
        label = LABEL_ALIASES.get(target.strip().casefold())
        if not separator or not source.strip() or label is None:
            raise EvaluationError(
                "Сопоставление меток пишется так: 0=negative,1=neutral,2=positive"
            )
        mapping[source.strip().casefold()] = label
    return mapping


def compute_metrics(
    pairs: Iterable[tuple[SentimentLabel, SentimentLabel]],
) -> Metrics:
    confusion: dict[SentimentLabel, dict[SentimentLabel, int]] = {
        expected: dict.fromkeys(SENTIMENT_LABELS, 0) for expected in SENTIMENT_LABELS
    }
    for expected, predicted in pairs:
        confusion[expected][predicted] += 1
    support = sum(sum(row.values()) for row in confusion.values())
    if not support:
        raise ValueError("Нет примеров для оценки")
    classes = {}
    for label in SENTIMENT_LABELS:
        true_positive = confusion[label][label]
        predicted = sum(confusion[expected][label] for expected in SENTIMENT_LABELS)
        actual = sum(confusion[label].values())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        classes[label] = ClassMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            support=actual,
        )
    present = [
        label
        for label in SENTIMENT_LABELS
        if classes[label].support
        or any(confusion[expected][label] for expected in SENTIMENT_LABELS)
    ]
    return Metrics(
        support=support,
        accuracy=round(
            sum(confusion[label][label] for label in SENTIMENT_LABELS) / support, 4
        ),
        macro_f1=round(sum(classes[label].f1 for label in present) / len(present), 4),
        classes=classes,
        confusion=confusion,
    )


def _read_records(path: Path) -> Iterable[SentimentRecord]:
    try:
        with path.open("rb") as journal:
            for number, line in enumerate(journal, start=1):
                try:
                    yield SentimentRecord.model_validate_json(line)
                except ValidationError:
                    raise EvaluationError(
                        f"Некорректная запись sentiment.jsonl. Строка: {number}"
                    ) from None
    except OSError:
        raise EvaluationError("Не удалось прочитать sentiment.jsonl") from None


def evaluate_sentiment(
    report_path: Path,
    label_mapping: Mapping[str, SentimentLabel] | None = None,
    *,
    labels: Mapping[str, Any] | None = None,
    annotators: Iterable[str] | None = None,
) -> EvaluationReport:
    allowed = None if annotators is None else tuple(sorted(set(annotators)))
    report_path = Path(report_path)
    try:
        report = SentimentReport.model_validate_json(
            report_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError):
        raise EvaluationError("Не удалось прочитать sentiment_report.json") from None
    mapping = {**LABEL_ALIASES, **dict(label_mapping or {})}
    counts: Counter[str] = Counter()
    unmapped: Counter[str] = Counter()
    overall: list[tuple[SentimentLabel, SentimentLabel]] = []
    groups: defaultdict[str, list[tuple[SentimentLabel, SentimentLabel]]] = defaultdict(
        list
    )
    for record in _read_records(report_path.parent / "sentiment.jsonl"):
        counts["records"] += 1
        if labels is None:
            raw = record.dataset_label
        else:
            entry = labels.get(record.comment_id)
            raw = (
                None
                if entry is None
                or (allowed is not None and entry.annotator not in allowed)
                else entry.label
            )
        if raw is None:
            counts["unlabeled"] += 1
            continue
        key = raw.strip().casefold()
        if key in SKIP_LABELS:
            counts["skipped"] += 1
            continue
        expected = mapping.get(key)
        if expected is None:
            counts["unmapped"] += 1
            unmapped[raw.strip()] += 1
            continue
        counts["evaluated"] += 1
        pair = (expected, record.label)
        overall.append(pair)
        groups[language_group(record.language)].append(pair)
    created = datetime.now(UTC)
    evaluation = EvaluationReport(
        evaluation_id=f"eval_{created.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:12]}",
        sentiment_report=report_path.resolve(),
        analysis_id=report.analysis_id,
        model_id=report.model_id,
        created_at=created,
        label_source="dataset" if labels is None else "store",
        annotators=allowed,
        label_mapping=dict(label_mapping or {}),
        counters=EvaluationCounters(
            records=counts["records"],
            unlabeled=counts["unlabeled"],
            skipped=counts["skipped"],
            unmapped=counts["unmapped"],
            evaluated=counts["evaluated"],
            unmapped_labels=dict(unmapped),
        ),
        overall=compute_metrics(overall) if overall else None,
        groups={
            group: compute_metrics(pairs) for group, pairs in sorted(groups.items())
        },
    )
    target = report_path.parent / f"{evaluation.evaluation_id}.json"
    temporary = report_path.parent / f".{evaluation.evaluation_id}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as file:
            file.write(evaluation.model_dump_json(indent=2) + "\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(target)
    except OSError:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise StorageError("Не удалось сохранить результат оценки") from None
    return evaluation
