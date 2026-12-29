import json
from dataclasses import replace
from typing import Never

from comment_sources.contracts import CommentPage, PageReadError, SourceRecord
from comment_sources.vk_client import VK_MAX_PAGE_SIZE, VkCommentsClient
from comment_sources.vk_comments import parse_vk_comment_page

_TOKEN_PREFIX = "vk-offset:"


def _read_position(
    continuation: str | None,
) -> tuple[int, int | None, int | None, tuple[str, ...]]:
    if continuation is None:
        return 0, None, None, ()
    position = None
    if continuation.startswith(_TOKEN_PREFIX):
        try:
            position = json.loads(continuation.removeprefix(_TOKEN_PREFIX))
        except (ValueError, RecursionError):
            pass
    if isinstance(position, list) and len(position) == 4:
        offset, count, level_count, keys = position
        if (
            type(offset) is int
            and offset > 0
            and type(count) is int
            and count > offset
            and (
                level_count is None
                or (type(level_count) is int and offset < level_count <= count)
            )
            and isinstance(keys, list)
            and 0 < len(keys) <= min(offset, VK_MAX_PAGE_SIZE)
            and all(isinstance(key, str) and key for key in keys)
        ):
            return offset, count, level_count, tuple(keys)
    raise PageReadError(
        "Некорректный токен продолжения VK", reason="invalidVkPageToken"
    )


def _read_counts(payload: object) -> tuple[int, int | None]:
    response = payload.get("response") if isinstance(payload, dict) else None
    if isinstance(response, dict):
        count = response.get("count")
        level_count = response.get("current_level_count")
        if type(count) is int and count >= 0:
            if type(level_count) is int and 0 <= level_count <= count:
                return count, level_count
            if level_count is None and "current_level_count" not in response:
                return count, None
    raise PageReadError("Некорректный счётчик комментариев VK", reason="invalidVkPage")


def _inconsistent_page() -> PageReadError:
    return PageReadError(
        "VK вернул неполную или противоречивую страницу",
        reason="vkInconsistentPage",
    )


class VkCommentPageReader:
    """Читает страницы комментариев одного поста VK через общий контракт."""

    def __init__(
        self,
        client: VkCommentsClient,
        *,
        owner_id: int,
        post_id: int,
        page_size: int = VK_MAX_PAGE_SIZE,
    ) -> None:
        self._client = client
        self._owner_id = owner_id
        self._post_id = post_id
        self._page_size = page_size

    def fetch_page(
        self, continuation: str | None, /
    ) -> CommentPage[SourceRecord, Never]:
        offset, previous_count, known_level_count, previous_keys = _read_position(
            continuation
        )
        # Повторно читаем последний комментарий вместе с очередной порцией.
        overlap = int(bool(previous_keys))
        request_size = (
            min(self._page_size + overlap, VK_MAX_PAGE_SIZE)
            if overlap
            else self._page_size
        )
        payload = self._client.fetch_page_payload(
            owner_id=self._owner_id,
            post_id=self._post_id,
            page_size=request_size,
            offset=offset - overlap,
        )
        page = parse_vk_comment_page(
            payload,
            owner_id=self._owner_id,
            post_id=self._post_id,
            next_page_token=None,
        )
        count, level_count = _read_counts(payload)
        if len(page.items) > request_size or (overlap and not page.items):
            raise _inconsistent_page()

        if known_level_count is not None and level_count is not None:
            count_changed = known_level_count != level_count
        else:
            count_changed = previous_count is not None and previous_count != count
        if count_changed or (overlap and page.items[0].key != previous_keys[-1]):
            raise PageReadError(
                "VK вернул другой счётчик или границу страницы комментариев",
                reason="vkPageShifted",
            )
        if level_count is None:
            level_count = known_level_count
        total = count if level_count is None else level_count

        items = page.items[overlap:]
        keys = tuple(item.key for item in items)
        size = len(keys)
        distinct_keys = set(keys)
        if len(distinct_keys) != size or distinct_keys.intersection(previous_keys):
            raise PageReadError(
                "VK вернул повторяющиеся комментарии", reason="vkOverlappingPage"
            )
        next_offset = offset + size
        if next_offset > total or (size == 0 and next_offset < total):
            raise _inconsistent_page()
        next_token = None
        if next_offset < total:
            position = json.dumps(
                (next_offset, count, level_count, keys), separators=(",", ":")
            )
            next_token = _TOKEN_PREFIX + position
        return replace(page, items=items, next_page_token=next_token)
