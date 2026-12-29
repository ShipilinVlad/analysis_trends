from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    model_validator,
)

from youtube_analytics.analysis.adapters import (
    SentimentLabel,
    SentimentScores,
)
from youtube_analytics.models import (
    Count,
    Identifier,
    NonEmptyString,
    RetentionInfo,
    RunStatus,
    UtcDatetime,
)
from youtube_analytics.preprocessing.adapters import LanguageCode
from youtube_analytics.preprocessing.models import SourceType

NO_LANGUAGE_GROUP = "emoji"
CommentScope = Literal["video", "reply", "mention"]
COMMENT_SCOPES: tuple[CommentScope, ...] = ("video", "reply", "mention")


def comment_scope(parent_id: str | None, has_mention: bool) -> CommentScope:
    if parent_id is not None:
        return "reply"
    return "mention" if has_mention else "video"


def language_group(language: str | None) -> str:
    return NO_LANGUAGE_GROUP if language is None else language


class _AnalysisRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_default=True, allow_inf_nan=False
    )


class SentimentRecord(_AnalysisRecord):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    source_type: SourceType
    source_run_id: Identifier
    processing_id: Identifier
    comment_id: Identifier
    video_id: Identifier
    parent_id: Identifier | None = None
    published_at: UtcDatetime | None
    language: LanguageCode | None
    scope: CommentScope
    dataset_label: StrictStr | None = None
    label: SentimentLabel
    scores: SentimentScores
    model_id: NonEmptyString

    @model_validator(mode="after")
    def validate_label(self) -> Self:
        if getattr(self.scores, self.label) < getattr(self.scores, self.scores.best):
            raise ValueError("Метка должна иметь наибольшую вероятность")
        if (self.scope == "reply") != (self.parent_id is not None):
            raise ValueError("Ответом считается только запись с родителем")
        return self


class SentimentSource(_AnalysisRecord):
    preprocessing_report: Path
    prepared_comments: Path
    processing_id: Identifier
    source_run_id: Identifier
    source_type: SourceType
    preprocessing_status: RunStatus


class SentimentCounters(_AnalysisRecord):
    input_records: Count = 0
    eligible_records: Count = 0
    skipped_records: Count = 0
    unsupported_records: Count = 0
    analyzed_records: Count = 0
    label_counts: dict[str, dict[SentimentLabel, Count]] = Field(default_factory=dict)
    scope_counts: dict[CommentScope, dict[SentimentLabel, Count]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if (
            self.input_records
            != self.eligible_records + self.skipped_records + self.unsupported_records
        ):
            raise ValueError(
                "Каждая запись допущена к анализу, пропущена или не поддержана моделью"
            )
        if self.analyzed_records > self.eligible_records:
            raise ValueError("Проанализировано больше, чем допущено")
        for counts in (self.label_counts, self.scope_counts):
            if (
                sum(sum(labels.values()) for labels in counts.values())
                != self.analyzed_records
            ):
                raise ValueError("Счётчики меток должны совпадать с числом результатов")
        return self


class SentimentIssue(_AnalysisRecord):
    stage: Literal["source", "model", "storage"]
    code: Literal[
        "invalid_preprocessing_report",
        "invalid_prepared_record",
        "source_changed",
        "model_failed",
        "output_write_failed",
    ]
    line_number: int | None = Field(default=None, gt=0, strict=True)


class SentimentReport(_AnalysisRecord):
    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    analysis_id: Identifier
    source: SentimentSource
    adapter_id: NonEmptyString
    model_id: NonEmptyString
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    status: RunStatus = RunStatus.RUNNING
    input_complete: StrictBool = False
    retention: RetentionInfo | None
    counters: SentimentCounters = Field(default_factory=SentimentCounters)
    files: dict[str, Path] = Field(default_factory=dict)
    errors: tuple[SentimentIssue, ...] = ()

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.status == RunStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError("Незавершённый анализ не имеет даты окончания")
        elif self.finished_at is None or self.finished_at < self.started_at:
            raise ValueError("Нужна корректная дата окончания анализа")
        if self.source.source_type == "youtube" and self.retention is None:
            raise ValueError("Анализ данных YouTube наследует срок хранения")
        if self.source.source_type != "youtube" and self.retention is not None:
            raise ValueError("Импортированный набор не имеет срока хранения")
        if self.status == RunStatus.COMPLETED and (
            not self.input_complete
            or self.errors
            or self.counters.analyzed_records != self.counters.eligible_records
            or self.source.preprocessing_status != RunStatus.COMPLETED
        ):
            raise ValueError("Неполный анализ нельзя объявлять completed")
        return self
