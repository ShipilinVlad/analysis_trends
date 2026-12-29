from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol, Self

from youtube_analytics.errors import ApiError, InvalidRequestError
from youtube_analytics.models import (
    CollectionSettings,
    Page,
    SearchHit,
    SearchQuery,
    VideoRecord,
)


class SearchClient(Protocol):
    def search_videos(
        self,
        query: SearchQuery,
        settings: CollectionSettings,
        page_token: str | None = None,
    ) -> Page[VideoRecord]: ...


@dataclass(frozen=True)
class SearchCandidate:
    video: VideoRecord
    hit: SearchHit
    within_period: bool


@dataclass(frozen=True)
class SearchMatch:
    candidate: SearchCandidate
    first_video: bool
    first_query_hit: bool


@dataclass(frozen=True)
class SearchFailure:
    query_id: str
    error: ApiError


class SearchCandidates(Iterator[SearchMatch | SearchFailure]):
    def __init__(
        self,
        client: SearchClient,
        queries: tuple[SearchQuery, ...],
        settings: CollectionSettings,
        *,
        on_exhausted: Callable[[str], None] | None = None,
    ) -> None:
        if len({query.query_id for query in queries}) != len(queries):
            raise InvalidRequestError("ID поисковых запросов должны быть уникальными")
        self._requests_stopped = False
        self._on_exhausted = on_exhausted
        self._blocked: set[str] = set()
        self._exhausted: set[str] = set()
        self._streams = {
            query.query_id: self._candidates(client, query, settings)
            for query in queries
        }
        self._pending = deque(self._streams)
        self._videos: dict[str, VideoRecord] = {}
        self._hits: dict[tuple[str, str], SearchHit] = {}

    @property
    def videos(self) -> tuple[VideoRecord, ...]:
        return tuple(self._videos.values())

    @property
    def hits(self) -> tuple[SearchHit, ...]:
        return tuple(self._hits.values())

    @property
    def exhausted_query_ids(self) -> frozenset[str]:
        return frozenset(self._exhausted)

    def stop_requests(self) -> None:
        self._requests_stopped = True

    def _candidates(
        self, client: SearchClient, query: SearchQuery, settings: CollectionSettings
    ) -> Iterator[SearchCandidate]:
        def can_request() -> bool:
            if self._requests_stopped:
                self._blocked.add(query.query_id)
                return False
            return True

        for page in iter_search_pages(
            client, query, settings, _can_request=can_request
        ):
            yield from page

    def stop_query(self, query_id: str) -> None:
        if query_id not in self._streams:
            raise InvalidRequestError("Неизвестный ID поискового запроса")
        self._pending = deque(key for key in self._pending if key != query_id)

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> SearchMatch | SearchFailure:
        while self._pending:
            query_id = self._pending.popleft()
            try:
                candidate = next(self._streams[query_id])
            except StopIteration:
                if query_id not in self._blocked:
                    self._exhausted.add(query_id)
                    if self._on_exhausted is not None:
                        self._on_exhausted(query_id)
                continue
            except ApiError as error:
                return SearchFailure(query_id=query_id, error=error)
            self._pending.append(query_id)
            video_id = candidate.video.video_id
            hit_key = (query_id, video_id)
            first_video = video_id not in self._videos
            first_query_hit = hit_key not in self._hits
            if first_video:
                self._videos[video_id] = candidate.video
            if first_query_hit:
                self._hits[hit_key] = candidate.hit
            return SearchMatch(candidate, first_video, first_query_hit)
        raise StopIteration


def iter_search_pages(
    client: SearchClient,
    query: SearchQuery,
    settings: CollectionSettings,
    *,
    _can_request: Callable[[], bool] | None = None,
) -> Iterator[tuple[SearchCandidate, ...]]:
    token = None
    seen_tokens = set()
    rank = 0
    while True:
        if _can_request is not None and not _can_request():
            return
        if token in seen_tokens:
            raise InvalidRequestError(
                "YouTube API повторил токен страницы поиска",
                reason="repeatedPageToken",
            )
        seen_tokens.add(token)
        page = client.search_videos(query, settings, token)
        candidates = []
        for video in page.items:
            rank += 1
            within_period = (
                settings.video_published_from is None
                or video.published_at >= settings.video_published_from
            ) and (
                settings.video_published_to is None
                or video.published_at < settings.video_published_to
            )
            candidates.append(
                SearchCandidate(
                    video=video,
                    hit=SearchHit(
                        query_id=query.query_id, video_id=video.video_id, rank=rank
                    ),
                    within_period=within_period,
                )
            )
        yield tuple(candidates)
        token = page.next_page_token
        if token is None:
            return
