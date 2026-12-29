from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Generic, Literal, Self, TypeVar

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from comment_sources.contracts import (
    Count,
    Identifier,
    ItemCounts,
    StopReason,
    UtcDatetime,
)

Limit = Annotated[int, Field(gt=0, strict=True)] | None
NonEmptyString = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, strict=True)
]
PublicName = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=100),
]
PublicNames = Annotated[tuple[PublicName, ...], Field(max_length=1000)]


def normalize_public_names(names: tuple[str, ...]) -> tuple[str, ...]:
    unique: dict[str, str] = {}
    for name in names:
        unique.setdefault(" ".join(name.casefold().split()), " ".join(name.split()))
    return tuple(unique[key] for key in sorted(unique))


DATA_RETENTION_PERIOD = timedelta(days=30)


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class Operation(StrEnum):
    SEARCH = "search"
    VIDEOS = "videos"
    TOP_LEVEL_COMMENTS = "top_level_comments"
    REPLIES = "replies"
    STORAGE = "storage"
    EXPORT = "export"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SearchQuery(_Record):
    query_id: NonEmptyString
    language_hint: Literal["ru", "en", "de"]
    text: NonEmptyString


class VideoRecord(_Record):
    video_id: NonEmptyString
    title: str
    published_at: UtcDatetime


class SearchHit(_Record):
    query_id: NonEmptyString
    video_id: NonEmptyString
    rank: int = Field(gt=0, strict=True)


class CandidateDecision(_Record):
    hit: SearchHit
    reason: Literal[
        "usable",
        "outsidePeriod",
        "noComments",
        "incompleteComments",
        "commentsDisabled",
        "videoUnavailable",
    ]
    reused: bool = Field(default=False, strict=True)


class SearchQueryResult(_Record):
    query_id: NonEmptyString
    target: Limit
    usable_video_ids: tuple[Identifier, ...] = ()
    shortfall: Count | None
    stop_reason: StopReason | None = None


class CommentRecord(_Record):
    comment_id: Identifier
    video_id: Identifier
    parent_id: Identifier | None = None
    text: StrictStr
    published_at: UtcDatetime
    updated_at: UtcDatetime
    collected_at: UtcDatetime


class CommentThread(_Record):
    comment: CommentRecord
    total_reply_count: Count = 0

    @model_validator(mode="after")
    def validate_parent(self) -> Self:
        if self.comment.parent_id is not None:
            raise ValueError("Ветка должна содержать комментарий верхнего уровня")
        return self


class RecordIssue(_Record):
    field: Literal[
        "item",
        "snippet",
        "topLevelComment",
        "commentSnippet",
        "comment_id",
        "video_id",
        "parent_id",
        "textDisplay",
        "publishedAt",
        "updatedAt",
        "totalReplyCount",
    ]
    code: Literal[
        "missing",
        "invalid_structure",
        "invalid_type",
        "invalid_value",
        "invalid_datetime",
        "mismatch",
        "unsafe_value",
    ]


class InvalidRecord(_Record):
    operation: Literal[Operation.TOP_LEVEL_COMMENTS, Operation.REPLIES]
    video_id: Identifier
    parent_id: Identifier | None = None
    collected_at: UtcDatetime
    item_index: Count
    page_index: Count | None = None
    fields: dict[
        Literal[
            "comment_id",
            "video_id",
            "parent_id",
            "textDisplay",
            "publishedAt",
            "updatedAt",
            "totalReplyCount",
        ],
        StrictStr | StrictInt | StrictFloat | StrictBool | None,
    ] = Field(default_factory=dict)
    issues: tuple[RecordIssue, ...] = Field(min_length=1)


# Эту модель импортируют модули сборщика, обрабатываемые старыми инструментами.
_PageItemT_co = TypeVar("_PageItemT_co", covariant=True)


class Page(_Record, Generic[_PageItemT_co]):
    items: tuple[_PageItemT_co, ...] = ()
    invalid_records: tuple[InvalidRecord, ...] = ()
    next_page_token: NonEmptyString | None = None


class CollectionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    schema_version: int = Field(default=1, ge=1, le=1, strict=True)
    max_videos_per_language: Limit = 10
    max_top_level_comments_per_video: Limit = 500
    include_replies: bool = Field(default=True, strict=True)
    max_replies_per_thread: Limit = 100
    video_order: Literal["relevance", "date", "viewCount"] = "relevance"
    video_published_from: AwareDatetime | None = None
    video_published_to: AwareDatetime | None = None
    comment_published_from: AwareDatetime | None = None
    comment_published_to: AwareDatetime | None = None
    export_format: Literal["json", "csv"] = "json"
    output_dir: Path = Path("data/exports")
    public_names: PublicNames = ()
    frequent_names_min_comments: int = Field(default=3, ge=0, le=10000, strict=True)
    frequent_names_min_videos: int = Field(default=1, ge=1, le=10000, strict=True)

    @field_validator("public_names")
    @classmethod
    def normalize_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return normalize_public_names(names)

    @field_validator(
        "video_published_from",
        "video_published_to",
        "comment_published_from",
        "comment_published_to",
    )
    @classmethod
    def normalize_datetime(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None

    @field_validator("output_dir", mode="before")
    @classmethod
    def validate_output_dir(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("Папка результатов не должна быть пустой")
        return value

    @model_validator(mode="after")
    def validate_periods(self) -> Self:
        for start, end in (
            (self.video_published_from, self.video_published_to),
            (self.comment_published_from, self.comment_published_to),
        ):
            if start is not None and end is not None and start >= end:
                raise ValueError("Начало периода должно быть раньше его конца")
        return self


class RequestCounts(_Record):
    search: Count = 0
    videos: Count = 0
    top_level_comments: Count = 0
    replies: Count = 0


class RunCounters(_Record):
    videos_found: Count = 0
    videos_processed: Count = 0
    top_level_comments: Count = 0
    replies: Count = 0
    requests: RequestCounts = Field(default_factory=RequestCounts)
    item_counts: ItemCounts = Field(default_factory=ItemCounts)


class OperationReport(_Record):
    operation: Literal[
        Operation.SEARCH, Operation.TOP_LEVEL_COMMENTS, Operation.REPLIES
    ]
    query_id: NonEmptyString | None = None
    video_id: NonEmptyString | None = None
    parent_id: NonEmptyString | None = None
    stop_reason: StopReason | None = None
    collected: Count = 0

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.operation == Operation.SEARCH and self.query_id is None:
            raise ValueError("Для поиска нужен query_id")
        if self.operation != Operation.SEARCH and self.video_id is None:
            raise ValueError("Для сбора комментариев нужен video_id")
        if self.operation == Operation.REPLIES and self.parent_id is None:
            raise ValueError("Для сбора ответов нужен parent_id")
        return self


class ErrorRecord(_Record):
    operation: Operation
    code: int | None = Field(default=None, strict=True)
    reason: NonEmptyString
    video_id: NonEmptyString | None = None
    parent_id: NonEmptyString | None = None
    query_id: NonEmptyString | None = None


class CommentCollectionResult(_Record):
    operation: OperationReport
    requests: Count = 0
    errors: tuple[ErrorRecord, ...] = ()
    item_counts: ItemCounts = Field(default_factory=ItemCounts)


class RetentionInfo(_Record):
    data_refreshed_at: UtcDatetime
    review_due_at: UtcDatetime

    @model_validator(mode="after")
    def validate_deadline(self) -> Self:
        if self.review_due_at - self.data_refreshed_at != DATA_RETENTION_PERIOD:
            raise ValueError("Срок проверки должен наступать через 30 дней")
        return self


class RunReport(_Record):
    schema_version: int = Field(default=2, ge=2, le=2, strict=True)
    run_id: NonEmptyString
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    status: RunStatus = RunStatus.RUNNING
    settings: CollectionSettings
    retention: RetentionInfo | None = None
    queries: tuple[SearchQuery, ...] = ()
    requested_video_ids: tuple[Identifier, ...] = ()
    search_results: tuple[SearchQueryResult, ...] = ()
    candidates: tuple[CandidateDecision, ...] = ()
    files: dict[str, Path] = Field(default_factory=dict)
    counters: RunCounters = Field(default_factory=RunCounters)
    operations: tuple[OperationReport, ...] = ()
    errors: tuple[ErrorRecord, ...] = ()
    data_errors: bool = Field(default=False, strict=True)
    replies_scope: Literal["selected_parents"] = "selected_parents"

    @model_validator(mode="after")
    def validate_completion(self) -> Self:
        if self.data_errors != bool(self.counters.item_counts.invalid_records):
            raise ValueError(
                "data_errors должен соответствовать счётчику некорректных записей"
            )
        if self.data_errors and self.status == RunStatus.COMPLETED:
            raise ValueError("Запуск с ошибками данных не может иметь статус completed")
        if self.status == RunStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError("Незавершённый запуск не имеет времени окончания")
        elif self.finished_at is None:
            raise ValueError("Для завершённого запуска нужно время окончания")
        if self.finished_at is not None and self.finished_at < self.started_at:
            raise ValueError("Запуск не может закончиться раньше начала")
        return self
