from datetime import UTC, datetime
from unittest.mock import Mock, call

import pytest

from youtube_analytics.errors import InvalidRequestError, QuotaExceededError
from youtube_analytics.models import CollectionSettings, Page, SearchQuery, VideoRecord
from youtube_analytics.search import iter_search_pages


def video(video_id: str, day: int = 11) -> VideoRecord:
    return VideoRecord(
        video_id=video_id,
        title=video_id,
        published_at=datetime(2026, 11, day, tzinfo=UTC),
    )


@pytest.fixture
def query() -> SearchQuery:
    return SearchQuery(query_id="query-ru", language_hint="ru", text="тест")


def test_pages_are_lazy_and_preserve_rank_and_query(query) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("b"), video("a")), next_page_token="second"),
        Page(items=(video("b"), video("c"))),
    ]
    settings = CollectionSettings(max_videos_per_language=1)
    pages = iter_search_pages(client, query, settings)
    client.search_videos.assert_not_called()
    first = next(pages)
    client.search_videos.assert_called_once_with(query, settings, None)
    second = next(pages)
    assert [item.video.video_id for item in (*first, *second)] == ["b", "a", "b", "c"]
    assert [item.hit.rank for item in (*first, *second)] == [1, 2, 3, 4]
    assert all(item.hit.query_id == query.query_id for item in (*first, *second))
    assert all(item.hit.video_id == item.video.video_id for item in (*first, *second))
    assert list(pages) == []
    assert client.search_videos.call_args_list == [
        call(query, settings, None),
        call(query, settings, "second"),
    ]


def test_empty_page_with_token_continues_and_empty_final_page_stops(query) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(next_page_token="second"),
        Page(items=(video("a"),), next_page_token="last"),
        Page(),
    ]
    pages = list(iter_search_pages(client, query, CollectionSettings()))
    assert [len(page) for page in pages] == [0, 1, 0]
    assert pages[1][0].hit.rank == 1
    assert client.search_videos.call_count == 3


def test_exact_period_marks_candidates_without_losing_original_ranks(query) -> None:
    client = Mock()
    client.search_videos.return_value = Page(
        items=tuple(video(str(day), day) for day in (9, 10, 11, 12))
    )
    settings = CollectionSettings(
        video_published_from=datetime(2026, 11, 10, tzinfo=UTC),
        video_published_to=datetime(2026, 11, 12, tzinfo=UTC),
        comment_published_from=datetime(2020, 1, 1, tzinfo=UTC),
        comment_published_to=datetime(2021, 1, 1, tzinfo=UTC),
    )
    candidates = next(iter_search_pages(client, query, settings))
    assert [item.within_period for item in candidates] == [False, True, True, False]
    assert [item.hit.rank for item in candidates] == [1, 2, 3, 4]


@pytest.mark.parametrize("tokens", [("same", "same"), ("a", "b", "a")])
def test_repeated_token_stops_before_repeating_request(query, tokens) -> None:
    client = Mock()
    client.search_videos.side_effect = [Page(next_page_token=token) for token in tokens]
    pages = iter_search_pages(client, query, CollectionSettings())
    for _ in tokens:
        assert next(pages) == ()
    with pytest.raises(InvalidRequestError) as caught:
        next(pages)
    assert caught.value.reason == "repeatedPageToken"
    assert client.search_videos.call_count == len(tokens)


def test_search_failure_keeps_previously_delivered_page(query) -> None:
    client = Mock()
    failure = QuotaExceededError("Квота исчерпана", reason="quotaExceeded")
    client.search_videos.side_effect = [
        Page(items=(video("a"),), next_page_token="second"),
        failure,
    ]
    pages = iter_search_pages(client, query, CollectionSettings())
    first = next(pages)
    with pytest.raises(QuotaExceededError) as caught:
        next(pages)
    assert caught.value is failure
    assert first[0].video.video_id == "a"
    assert client.search_videos.call_count == 2


def test_stopping_iteration_does_not_fetch_more_pages(query) -> None:
    client = Mock()
    client.search_videos.return_value = Page(
        items=(video("a"),), next_page_token="second"
    )
    pages = iter_search_pages(client, query, CollectionSettings())
    assert next(pages)[0].within_period is True
    pages.close()
    client.search_videos.assert_called_once()
