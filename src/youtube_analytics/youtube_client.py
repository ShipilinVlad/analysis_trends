import json
from datetime import UTC, datetime
from http.client import HTTPException
from random import uniform
from time import sleep
from types import TracebackType
from typing import Self

import httplib2
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpRequest
from pydantic import SecretStr, TypeAdapter, ValidationError

from youtube_analytics.errors import (
    AccessError,
    ApiError,
    CommentUnavailableError,
    InvalidRequestError,
    QuotaExceededError,
    TemporaryApiError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    Identifier,
    InvalidRecord,
    Operation,
    Page,
    RequestCounts,
    SearchQuery,
    VideoRecord,
)
from youtube_analytics.transport import SingleAttemptHttp
from youtube_analytics.validation import parse_comment_thread, parse_reply

THREAD_FIELDS = (
    "nextPageToken,items(snippet(videoId,totalReplyCount,"
    "topLevelComment(id,snippet(textDisplay,publishedAt,updatedAt))))"
)
REPLY_FIELDS = (
    "nextPageToken,items(id,snippet(parentId,textDisplay,publishedAt,updatedAt))"
)
SEARCH_FIELDS = "nextPageToken,items(id(videoId),snippet(title,publishedAt))"
VIDEO_FIELDS = "items(id,snippet(title,publishedAt))"
MAX_VIDEO_IDS = 50


def _http_error(error: HttpError) -> ApiError:
    status = error.resp.status
    try:
        reason = json.loads(error.content)["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, IndexError, TypeError):
        reason = None
    if reason == "commentsDisabled":
        return VideoUnavailableError(
            "Комментарии к видео отключены", code=status, reason="commentsDisabled"
        )
    if reason == "videoNotFound":
        return VideoUnavailableError(
            "Видео недоступно", code=status, reason="videoNotFound"
        )
    if reason == "commentNotFound":
        return CommentUnavailableError(
            "Родительский комментарий недоступен", code=status, reason="commentNotFound"
        )
    if reason in ("quotaExceeded", "dailyLimitExceeded"):
        return QuotaExceededError(
            "Квота YouTube API исчерпана", code=status, reason=reason
        )
    if status == 429 or status >= 500:
        return TemporaryApiError(
            "Временная ошибка YouTube API", code=status, reason="temporaryError"
        )
    if status in (401, 403):
        return AccessError(
            "Проверьте API-ключ, включение API и ограничения доступа",
            code=status,
            reason="accessDenied",
        )
    if status == 400:
        return InvalidRequestError(
            "YouTube API отклонил параметры запроса",
            code=status,
            reason="invalidPageToken"
            if reason == "invalidPageToken"
            else "invalidRequest",
        )
    return ApiError(
        "Не удалось получить данные через YouTube API",
        code=status,
        reason="httpError",
    )


class YouTubeClient:
    def __init__(self, api_key: SecretStr) -> None:
        if not api_key.get_secret_value().strip():
            raise AccessError("Не задан YOUTUBE_API_KEY")
        self._api_key = api_key
        self._request_counts = RequestCounts()
        self._service = build(
            "youtube",
            "v3",
            developerKey=api_key.get_secret_value(),
            http=SingleAttemptHttp(timeout=30),
            cache_discovery=False,
            static_discovery=True,
            num_retries=0,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._service.close()

    @property
    def request_counts(self) -> RequestCounts:
        return self._request_counts

    def _execute(self, request: HttpRequest, operation: Operation) -> object:
        attempt = 0
        while True:
            attempt += 1
            self._request_counts = self._request_counts.model_copy(
                update={
                    operation.value: getattr(self._request_counts, operation.value) + 1
                }
            )
            try:
                return request.execute(num_retries=0)
            except HttpError as error:
                failure = _http_error(error)
            except (OSError, HTTPException, httplib2.HttpLib2Error):
                failure = TemporaryApiError(
                    "Не удалось соединиться с YouTube API", reason="networkError"
                )
            if not isinstance(failure, TemporaryApiError) or attempt == 5:
                raise failure from None
            sleep(2 ** (attempt - 1) + uniform(0, 1))

    def search_videos(
        self,
        query: SearchQuery,
        settings: CollectionSettings,
        page_token: str | None = None,
    ) -> Page[VideoRecord]:
        parameters = {
            "part": "snippet",
            "type": "video",
            "q": query.text,
            "relevanceLanguage": query.language_hint,
            "order": settings.video_order,
            "maxResults": 50,
            "fields": SEARCH_FIELDS,
        }
        for parameter, value in (
            ("publishedAfter", settings.video_published_from),
            ("publishedBefore", settings.video_published_to),
        ):
            if value is not None:
                parameters[parameter] = (
                    value.astimezone(UTC).isoformat().replace("+00:00", "Z")
                )
        if page_token is not None:
            if not page_token.strip():
                raise InvalidRequestError("Пустой токен страницы")
            parameters["pageToken"] = page_token
        response = self._execute(
            self._service.search().list(**parameters), Operation.SEARCH
        )
        try:
            if not isinstance(response, dict):
                raise TypeError
            items = response.get("items", [])
            if not isinstance(items, list):
                raise TypeError
            videos = tuple(
                VideoRecord(
                    video_id=TypeAdapter(Identifier).validate_python(
                        item["id"]["videoId"]
                    ),
                    title=TypeAdapter(str).validate_python(
                        item["snippet"]["title"], strict=True
                    ),
                    published_at=item["snippet"]["publishedAt"],
                )
                for item in items
            )
            return Page[VideoRecord](
                items=videos, next_page_token=response.get("nextPageToken")
            )
        except (KeyError, TypeError, ValueError):
            raise ApiError("YouTube API вернул некорректные данные поиска") from None

    def fetch_videos(self, video_ids: tuple[str, ...]) -> tuple[VideoRecord, ...]:
        if not video_ids or len(video_ids) > MAX_VIDEO_IDS:
            raise InvalidRequestError(f"Нужно от 1 до {MAX_VIDEO_IDS} ID видео")
        response = self._execute(
            self._service.videos().list(
                part="snippet",
                id=",".join(video_ids),
                maxResults=MAX_VIDEO_IDS,
                fields=VIDEO_FIELDS,
            ),
            Operation.VIDEOS,
        )
        try:
            if not isinstance(response, dict):
                raise TypeError
            items = response.get("items", [])
            if not isinstance(items, list):
                raise TypeError
            return tuple(
                VideoRecord(
                    video_id=TypeAdapter(Identifier).validate_python(item["id"]),
                    title=TypeAdapter(str).validate_python(
                        item["snippet"]["title"], strict=True
                    ),
                    published_at=item["snippet"]["publishedAt"],
                )
                for item in items
            )
        except (KeyError, TypeError, ValueError):
            raise ApiError("YouTube API вернул некорректные данные видео") from None

    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]:
        if not video_id.strip():
            raise InvalidRequestError("Нужен ID видео")
        parameters = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "order": "time",
            "textFormat": "plainText",
            "fields": THREAD_FIELDS,
        }
        if page_token is not None:
            if not page_token.strip():
                raise InvalidRequestError("Пустой токен страницы")
            parameters["pageToken"] = page_token
        response = self._execute(
            self._service.commentThreads().list(**parameters),
            Operation.TOP_LEVEL_COMMENTS,
        )

        collected_at = datetime.now(UTC)
        try:
            if not isinstance(response, dict):
                raise TypeError
            items = response.get("items", [])
            if not isinstance(items, list):
                raise TypeError
            threads = []
            invalid = []
            for index, item in enumerate(items):
                parsed = parse_comment_thread(
                    item,
                    video_id,
                    collected_at,
                    index,
                    secrets=(self._api_key.get_secret_value(),),
                )
                if isinstance(parsed, InvalidRecord):
                    invalid.append(parsed)
                else:
                    threads.append(parsed)
            return Page[CommentThread](
                items=tuple(threads),
                invalid_records=tuple(invalid),
                next_page_token=response.get("nextPageToken"),
            )
        except (KeyError, TypeError, ValueError):
            raise ApiError(
                "YouTube API вернул некорректные данные комментариев"
            ) from None

    def fetch_replies(
        self, video_id: str, parent_id: str, page_token: str | None = None
    ) -> Page[CommentRecord]:
        try:
            TypeAdapter(Identifier).validate_python(video_id)
            TypeAdapter(Identifier).validate_python(parent_id)
        except ValidationError:
            raise InvalidRequestError("Нужны корректные ID видео и родителя") from None
        parameters = {
            "part": "snippet",
            "parentId": parent_id,
            "maxResults": 100,
            "textFormat": "plainText",
            "fields": REPLY_FIELDS,
        }
        if page_token is not None:
            if not page_token.strip():
                raise InvalidRequestError("Пустой токен страницы")
            parameters["pageToken"] = page_token
        response = self._execute(
            self._service.comments().list(**parameters), Operation.REPLIES
        )
        collected_at = datetime.now(UTC)
        try:
            if not isinstance(response, dict):
                raise TypeError
            items = response.get("items", [])
            if not isinstance(items, list):
                raise TypeError
            replies = []
            invalid = []
            for index, item in enumerate(items):
                parsed = parse_reply(
                    item,
                    video_id,
                    parent_id,
                    collected_at,
                    index,
                    secrets=(self._api_key.get_secret_value(),),
                )
                if isinstance(parsed, InvalidRecord):
                    invalid.append(parsed)
                else:
                    replies.append(parsed)
            return Page[CommentRecord](
                items=tuple(replies),
                invalid_records=tuple(invalid),
                next_page_token=response.get("nextPageToken"),
            )
        except (KeyError, TypeError, ValueError):
            raise ApiError("YouTube API вернул некорректные данные ответов") from None
