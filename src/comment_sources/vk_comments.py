from datetime import UTC, datetime
from typing import Annotated, Never

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from comment_sources.contracts import (
    CommentPage,
    PageComment,
    PageReadError,
    SourceRecord,
)


class _VkWallComment(BaseModel):
    model_config = ConfigDict(strict=True)

    id: Annotated[int, Field(gt=0)]
    date: Annotated[int, Field(ge=0)]
    text: str

    @field_validator("text")
    @classmethod
    def require_utf8(cls, value: str) -> str:
        value.encode("utf-8")
        return value


class _VkWallCommentsPage(BaseModel):
    model_config = ConfigDict(strict=True)

    items: list[_VkWallComment]


def parse_vk_comment_page(
    payload: object,
    *,
    owner_id: int,
    post_id: int,
    next_page_token: str | None,
) -> CommentPage[SourceRecord, Never]:
    """Преобразовать одну страницу wall.getComments.

    ID владельца, поста и токен продолжения задаёт вызывающий код.
    """
    if not isinstance(payload, dict):
        raise PageReadError(
            "VK не вернул страницу комментариев", reason="invalidVkPage"
        )
    if "error" in payload:
        error = payload["error"]
        code = error.get("error_code") if isinstance(error, dict) else None
        if type(code) is int:
            raise PageReadError("VK вернул ошибку", code=code, reason="vkApiError")
        raise PageReadError("Некорректная ошибка VK", reason="invalidVkPage")
    try:
        response = _VkWallCommentsPage.model_validate(payload.get("response"))
    except ValidationError:
        response = None
    if response is None:
        raise PageReadError(
            "Некорректная страница комментариев VK", reason="invalidVkPage"
        )

    group_id = f"vk_{owner_id}_{post_id}"
    items = []
    for comment in response.items:
        try:
            published_at = datetime.fromtimestamp(comment.date, UTC)
        except (OverflowError, OSError, ValueError):
            published_at = None
        if published_at is None:
            raise PageReadError(
                "Некорректная дата комментария VK", reason="invalidVkPage"
            )
        record_id = f"{group_id}_{comment.id}"
        record = SourceRecord(
            record_id=record_id,
            group_id=group_id,
            text=comment.text,
            published_at=published_at,
        )
        items.append(PageComment(record_id, published_at, record))

    return CommentPage(items=tuple(items), next_page_token=next_page_token)
