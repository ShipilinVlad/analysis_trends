from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from youtube_analytics.comment_pages import (
    CommentPage,
    PageComment,
    PageReadError,
    collect_comment_pages,
)
from youtube_analytics.models import StopReason


@dataclass(frozen=True)
class VkComment:
    owner_id: int
    post_id: int
    comment_id: int
    text: str


@dataclass(frozen=True)
class InvalidVkComment:
    field: str


class FakeVkReader:
    def __init__(
        self, *pages: CommentPage[VkComment, InvalidVkComment] | PageReadError
    ) -> None:
        self.pages = iter(pages)
        self.calls: list[str | None] = []

    def fetch_page(
        self, continuation: str | None, /
    ) -> CommentPage[VkComment, InvalidVkComment]:
        self.calls.append(continuation)
        page = next(self.pages)
        if isinstance(page, PageReadError):
            raise page
        return page


def vk_comment(
    comment_id: int, *, post_id: int = 456, text: str = "Текст"
) -> PageComment[VkComment]:
    return PageComment(
        key=f"vk_-123_{post_id}_{comment_id}",
        published_at=datetime(2026, 12, 9, tzinfo=UTC),
        value=VkComment(-123, post_id, comment_id, text),
    )


def test_collects_vk_records_and_passes_through_opaque_continuation() -> None:
    first, second = vk_comment(101), vk_comment(102)
    rejected = InvalidVkComment("date")
    reader = FakeVkReader(
        CommentPage(items=(first,), next_page_token="vk-position:next"),
        CommentPage(items=(first, second), invalid_records=(rejected,)),
    )
    saved: list[VkComment] = []
    rejected_pages: list[tuple[int, tuple[InvalidVkComment, ...]]] = []

    def save_invalid(records: tuple[InvalidVkComment, ...], page_index: int) -> None:
        rejected_pages.append((page_index, records))

    result = collect_comment_pages(reader, saved.extend, on_invalid=save_invalid)

    assert reader.calls == [None, "vk-position:next"]
    assert saved == [first.value, second.value]
    assert rejected_pages == [(1, (rejected,))]
    assert result.stop_reason == StopReason.EXHAUSTED
    assert result.error is None
    assert result.item_counts.received_items == 4
    assert result.item_counts.saved_comments == 2
    assert result.item_counts.duplicate_ids == 1
    assert result.item_counts.invalid_records == 1


def test_source_returning_all_comments_in_one_response_is_called_once() -> None:
    first, second = vk_comment(101), vk_comment(102)
    reader = FakeVkReader(CommentPage(items=(first, second)))
    saved: list[VkComment] = []

    result = collect_comment_pages(reader, saved.extend)

    assert reader.calls == [None]
    assert saved == [first.value, second.value]
    assert result.stop_reason == StopReason.EXHAUSTED
    assert result.requests == 1


def test_shared_dedup_skips_repeat_and_keeps_same_local_id_on_another_post() -> None:
    first = vk_comment(101, post_id=456)
    repeated_comment = vk_comment(101, post_id=456, text="Текст изменился")
    second = vk_comment(101, post_id=457)
    saved: list[VkComment] = []
    seen_ids: set[str] = set()

    collect_comment_pages(
        FakeVkReader(CommentPage(items=(first,))), saved.extend, seen_ids=seen_ids
    )
    repeated = collect_comment_pages(
        FakeVkReader(CommentPage(items=(repeated_comment,))),
        saved.extend,
        seen_ids=seen_ids,
    )
    collect_comment_pages(
        FakeVkReader(CommentPage(items=(second,))), saved.extend, seen_ids=seen_ids
    )

    assert saved == [first.value, second.value]
    assert repeated.item_counts.duplicate_ids == 1


def test_retry_saves_failed_page_without_repeating_the_saved_page() -> None:
    first, second = vk_comment(101), vk_comment(102)
    pages = (
        CommentPage(items=(first,), next_page_token="next"),
        CommentPage(items=(second, second)),
    )
    saved: list[VkComment] = []
    seen_ids: set[str] = set()

    def save_page(records: tuple[VkComment, ...]) -> None:
        if records == (second.value,):
            raise OSError("Не удалось записать страницу")
        saved.extend(records)

    with pytest.raises(OSError, match="Не удалось записать страницу"):
        collect_comment_pages(FakeVkReader(*pages), save_page, seen_ids=seen_ids)

    assert saved == [first.value]
    assert seen_ids == {first.key}

    result = collect_comment_pages(
        FakeVkReader(*pages), saved.extend, seen_ids=seen_ids
    )

    assert saved == [first.value, second.value]
    assert seen_ids == {first.key, second.key}
    assert result.stop_reason is StopReason.EXHAUSTED
    assert result.item_counts.saved_comments == 1
    assert result.item_counts.duplicate_ids == 2


def test_vk_page_failure_keeps_saved_records_and_reports_normalized_reason() -> None:
    first = vk_comment(101)
    error = PageReadError(
        "Достигнут лимит VK", stop_reason=StopReason.QUOTA_EXCEEDED, code=29
    )
    reader = FakeVkReader(
        CommentPage(items=(first,), next_page_token="vk-position:next"),
        error,
    )
    saved: list[VkComment] = []

    result = collect_comment_pages(reader, saved.extend)

    assert reader.calls == [None, "vk-position:next"]
    assert saved == [first.value]
    assert result.stop_reason == StopReason.QUOTA_EXCEEDED
    assert result.error is error
    assert result.requests == 2
    assert result.item_counts.saved_comments == 1
