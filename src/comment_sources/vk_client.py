import json
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPException, HTTPSConnection
from math import isfinite
from typing import Never
from urllib.parse import urlencode

from pydantic import SecretStr

from comment_sources.contracts import PageComment, PageReadError, SourceRecord
from comment_sources.vk_comments import parse_vk_comment_page

_API_VERSION = "5.199"
VK_MAX_PAGE_SIZE = 100


def _reject_json_constant(_: str) -> Never:
    raise ValueError("Числовая константа недопустима в JSON")


class VkCommentsClient:
    def __init__(self, access_token: str, *, timeout: float = 10.0) -> None:
        if not access_token.strip():
            raise ValueError("Нужен ключ доступа VK")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Таймаут VK должен быть конечным и положительным")

        self._access_token = SecretStr(access_token)
        self._timeout = timeout

    def fetch_first_page(
        self, *, owner_id: int, post_id: int, page_size: int = VK_MAX_PAGE_SIZE
    ) -> tuple[PageComment[SourceRecord], ...]:
        """Получить комментарии верхнего уровня с первой страницы поста."""
        payload = self.fetch_page_payload(
            owner_id=owner_id, post_id=post_id, offset=0, page_size=page_size
        )
        return parse_vk_comment_page(
            payload, owner_id=owner_id, post_id=post_id, next_page_token=None
        ).items

    def fetch_page_payload(
        self, *, owner_id: int, post_id: int, offset: int, page_size: int
    ) -> object:
        """Получить ответ wall.getComments для заданного смещения VK."""
        if type(owner_id) is not int or owner_id == 0:
            raise ValueError("Идентификатор владельца VK должен быть ненулевым целым")
        if type(post_id) is not int or post_id <= 0:
            raise ValueError("Идентификатор поста VK должен быть положительным целым")
        if type(offset) is not int or offset < 0:
            raise ValueError("Смещение страницы VK должно быть неотрицательным целым")
        if type(page_size) is not int or not 1 <= page_size <= VK_MAX_PAGE_SIZE:
            raise ValueError(
                f"Размер страницы VK должен быть от 1 до {VK_MAX_PAGE_SIZE}"
            )

        body = self._fetch_body(owner_id, post_id, offset, page_size)
        try:
            return json.loads(body, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            pass
        raise PageReadError("VK вернул некорректный JSON", reason="vkInvalidJson")

    def _fetch_body(
        self, owner_id: int, post_id: int, offset: int, page_size: int
    ) -> bytes:
        try:
            with closing(HTTPSConnection("api.vk.com", timeout=self._timeout)) as conn:
                conn.set_debuglevel(0)
                conn.request(
                    "POST",
                    "/method/wall.getComments",
                    body=urlencode(
                        {
                            "access_token": self._access_token.get_secret_value(),
                            "v": _API_VERSION,
                            "owner_id": owner_id,
                            "post_id": post_id,
                            "offset": offset,
                            "count": page_size,
                            "sort": "asc",
                            "preview_length": 0,
                            "thread_items_count": 0,
                        }
                    ).encode("ascii"),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                with conn.getresponse() as response:
                    if response.status != HTTPStatus.OK:
                        raise PageReadError(
                            "VK вернул ошибку HTTP",
                            code=response.status,
                            reason="vkHttpError",
                        )
                    return response.read()
        except TimeoutError:
            error = PageReadError("Истекло время ожидания VK", reason="vkTimeout")
        except (OSError, HTTPException):
            error = PageReadError("Сбой соединения с VK", reason="vkTransportError")
        raise error
