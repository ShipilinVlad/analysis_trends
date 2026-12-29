from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Generic, Literal, Protocol, Self, TypeVar

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    StringConstraints,
    model_validator,
)

from comment_sources.errors import ApiError

Identifier = Annotated[
    str, StringConstraints(strict=True, min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
Count = Annotated[int, Field(ge=0, strict=True)]


class SourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: Identifier
    group_id: Identifier
    parent_id: Identifier | None = None
    text: StrictStr
    published_at: UtcDatetime | None = None
    updated_at: UtcDatetime | None = None
    collected_at: UtcDatetime | None = None
    label: StrictStr | None = None


class StopReason(StrEnum):
    EXHAUSTED = "exhausted"
    LIMIT_REACHED = "limit_reached"
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"
    QUOTA_EXCEEDED = "quota_exceeded"
    ERROR = "error"
    INTERRUPTED = "interrupted"
    SKIPPED = "skipped"


class ItemCounts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    received_items: Count = 0
    saved_comments: Count = 0
    invalid_records: Count = 0
    duplicate_ids: Count = 0
    excluded_by_period: Count = 0
    not_processed_due_to_limit: Count = 0

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        total = (
            self.saved_comments
            + self.invalid_records
            + self.duplicate_ids
            + self.excluded_by_period
            + self.not_processed_due_to_limit
        )
        if self.received_items != total:
            raise ValueError("Категории элементов должны в сумме давать received_items")
        return self


_CommentT_co = TypeVar("_CommentT_co", covariant=True)
_InvalidT_co = TypeVar("_InvalidT_co", covariant=True)


@dataclass(frozen=True)
class PageComment(Generic[_CommentT_co]):
    key: str
    published_at: datetime
    value: _CommentT_co


@dataclass(frozen=True)
class CommentPage(Generic[_CommentT_co, _InvalidT_co]):
    items: tuple[PageComment[_CommentT_co], ...] = ()
    invalid_records: tuple[_InvalidT_co, ...] = ()
    next_page_token: str | None = None


class PageReadError(ApiError):
    def __init__(
        self,
        message: str,
        *,
        stop_reason: Literal[
            StopReason.ERROR,
            StopReason.DISABLED,
            StopReason.UNAVAILABLE,
            StopReason.QUOTA_EXCEEDED,
        ] = StopReason.ERROR,
        code: int | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message, code=code, reason=reason)
        self.stop_reason = stop_reason


class CommentPageReader(Protocol[_CommentT_co, _InvalidT_co]):
    def fetch_page(
        self, continuation: str | None, /
    ) -> CommentPage[_CommentT_co, _InvalidT_co]:
        """Загрузить страницу для уже выбранной цели.

        Передайте None для первой страницы, затем передавайте next_page_token
        без изменений. Если токена нет, обход закончен. Пустая страница тоже
        может содержать токен продолжения. Если источник возвращает весь набор
        одним ответом, первая страница уже не содержит токена продолжения.

        Ключ комментария должен сохраняться при повторном чтении. Время
        публикации должно включать часовой пояс. При сбое выбрасывается
        PageReadError с общей причиной остановки и деталями для диагностики.
        """
        ...
