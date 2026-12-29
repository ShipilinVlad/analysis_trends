from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TypeVar

from comment_sources.contracts import (
    CommentPageReader,
    ItemCounts,
    PageReadError,
    StopReason,
)
from comment_sources.errors import StorageError

_CommentT = TypeVar("_CommentT")
_InvalidT = TypeVar("_InvalidT")


@dataclass(frozen=True)
class CommentScanResult:
    stop_reason: StopReason
    requests: int
    item_counts: ItemCounts
    error: PageReadError | None = None


def collect_comment_pages(  # noqa: UP047
    reader: CommentPageReader[_CommentT, _InvalidT],
    on_page: Callable[[tuple[_CommentT, ...]], None],
    *,
    limit: int | None = None,
    published_from: datetime | None = None,
    published_to: datetime | None = None,
    on_invalid: Callable[[tuple[_InvalidT, ...], int], None] | None = None,
    on_progress: Callable[[ItemCounts], StopReason | None] | None = None,
    seen_ids: set[str] | None = None,
) -> CommentScanResult:
    """Обойти страницы и отметить ключи после успешной обработки страницы.

    Возврат из on_page подтверждает сохранение всей переданной пачки. Если
    хранилище допускает частичную запись, повтор должен быть идемпотентным
    по ключам комментариев.
    """
    seen_ids = set() if seen_ids is None else seen_ids
    requested_tokens: set[str | None] = set()
    page_token = None
    requests = 0
    counts = dict.fromkeys(ItemCounts.model_fields, 0)

    def result(
        reason: StopReason, error: PageReadError | None = None
    ) -> CommentScanResult:
        return CommentScanResult(
            reason, requests, ItemCounts.model_validate(counts), error
        )

    while True:
        if page_token in requested_tokens:
            return result(
                StopReason.ERROR,
                PageReadError("Повторный токен страницы", reason="repeatedPageToken"),
            )
        requested_tokens.add(page_token)
        requests += 1
        try:
            page = reader.fetch_page(page_token)
        except PageReadError as error:
            return result(error.stop_reason, error)

        counts["received_items"] += len(page.items) + len(page.invalid_records)
        if page.invalid_records:
            if on_invalid is None:
                raise StorageError("Не задан обработчик некорректных записей")
            on_invalid(page.invalid_records, requests - 1)
            counts["invalid_records"] += len(page.invalid_records)

        selected = []
        page_keys: set[str] = set()
        for item in page.items:
            if item.key in seen_ids or item.key in page_keys:
                counts["duplicate_ids"] += 1
                continue
            page_keys.add(item.key)
            if published_from is not None and item.published_at < published_from:
                counts["excluded_by_period"] += 1
                continue
            if published_to is not None and item.published_at >= published_to:
                counts["excluded_by_period"] += 1
                continue
            if limit is not None and counts["saved_comments"] + len(selected) >= limit:
                counts["not_processed_due_to_limit"] += 1
                continue
            selected.append(item.value)
        if selected:
            on_page(tuple(selected))
            counts["saved_comments"] += len(selected)
        seen_ids.update(page_keys)

        stop_reason = (
            on_progress(ItemCounts.model_validate(counts))
            if on_progress is not None
            else None
        )
        if limit is not None and counts["saved_comments"] >= limit:
            return result(StopReason.LIMIT_REACHED)
        if page.next_page_token is None:
            return result(StopReason.EXHAUSTED)
        if stop_reason is not None:
            return result(stop_reason)
        page_token = page.next_page_token
