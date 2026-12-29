from datetime import UTC, datetime
from unittest.mock import Mock, call

import pytest

from youtube_analytics.errors import InvalidRequestError, QuotaExceededError
from youtube_analytics.models import CollectionSettings, Page, SearchQuery, VideoRecord
from youtube_analytics.search import SearchCandidates, SearchFailure, SearchMatch


def video(video_id: str) -> VideoRecord:
    return VideoRecord(
        video_id=video_id,
        title=video_id,
        published_at=datetime(2026, 11, 11, tzinfo=UTC),
    )


@pytest.fixture
def queries() -> tuple[SearchQuery, ...]:
    return (
        SearchQuery(query_id="ru", language_hint="ru", text="тест"),
        SearchQuery(query_id="en", language_hint="en", text="test"),
    )


def test_alternation_overlap_and_duplicates_keep_query_links(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("shared"), video("ru-only"), video("shared"))),
        Page(items=(video("shared"), video("en-only"))),
    ]
    search = SearchCandidates(client, queries, CollectionSettings())
    client.search_videos.assert_not_called()
    matches = list(search)
    assert all(isinstance(item, SearchMatch) for item in matches)
    assert [item.candidate.video.video_id for item in matches] == [
        "shared",
        "shared",
        "ru-only",
        "en-only",
        "shared",
    ]
    assert [item.first_video for item in matches] == [True, False, True, True, False]
    assert [item.first_query_hit for item in matches] == [True, True, True, True, False]
    assert [item.candidate.hit.rank for item in matches] == [1, 1, 2, 2, 3]
    assert [item.video_id for item in search.videos] == ["shared", "ru-only", "en-only"]
    assert [(hit.query_id, hit.video_id, hit.rank) for hit in search.hits] == [
        ("ru", "shared", 1),
        ("en", "shared", 1),
        ("ru", "ru-only", 2),
        ("en", "en-only", 2),
    ]


def test_pages_are_requested_only_when_query_buffer_is_empty(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("ru1"), video("ru2")), next_page_token="ru-next"),
        Page(items=(video("en1"),)),
        Page(items=(video("ru3"),)),
    ]
    settings = CollectionSettings()
    search = SearchCandidates(client, queries, settings)
    assert next(search).candidate.video.video_id == "ru1"
    assert client.search_videos.call_count == 1
    assert next(search).candidate.video.video_id == "en1"
    assert next(search).candidate.video.video_id == "ru2"
    assert client.search_videos.call_count == 2
    assert next(search).candidate.video.video_id == "ru3"
    assert list(search) == []
    assert client.search_videos.call_args_list == [
        call(queries[0], settings, None),
        call(queries[1], settings, None),
        call(queries[0], settings, "ru-next"),
    ]


def test_reaching_one_query_goal_can_stop_its_requests(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("ru1"),), next_page_token="unused"),
        Page(items=(video("en1"), video("en2"))),
    ]
    search = SearchCandidates(client, queries, CollectionSettings())
    next(search)
    search.stop_query("ru")
    search.stop_query("ru")
    assert [item.candidate.video.video_id for item in search] == ["en1", "en2"]
    assert client.search_videos.call_count == 2


def test_failure_keeps_found_candidates_and_identifies_query(queries) -> None:
    client = Mock()
    failure = QuotaExceededError("Квота исчерпана", reason="quotaExceeded")
    client.search_videos.side_effect = [
        Page(items=(video("ru1"),), next_page_token="next"),
        Page(items=(video("en1"), video("en2"))),
        failure,
    ]
    search = SearchCandidates(client, queries, CollectionSettings())
    next(search)
    next(search)
    event = next(search)
    assert isinstance(event, SearchFailure)
    assert event.query_id == "ru"
    assert event.error is failure
    assert next(search).candidate.video.video_id == "en2"
    assert list(search) == []
    assert [item.video_id for item in search.videos] == ["ru1", "en1", "en2"]


def test_period_rejection_preserves_candidate_for_reporting(queries) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("outside"),))
    search = SearchCandidates(
        client,
        queries[:1],
        CollectionSettings(video_published_to=datetime(2026, 11, 11, tzinfo=UTC)),
    )
    match = next(search)
    assert match.candidate.within_period is False
    assert match.candidate.hit.rank == 1
    assert search.videos == (video("outside"),)


def test_duplicate_query_ids_fail_before_network(queries) -> None:
    client = Mock()
    with pytest.raises(InvalidRequestError):
        SearchCandidates(client, (queries[0], queries[0]), CollectionSettings())
    client.search_videos.assert_not_called()


def test_empty_queries_do_not_send_requests() -> None:
    client = Mock()
    search = SearchCandidates(client, (), CollectionSettings())
    assert list(search) == []
    assert search.videos == search.hits == ()
    client.search_videos.assert_not_called()


def test_unknown_query_cannot_be_stopped(queries) -> None:
    search = SearchCandidates(Mock(), queries, CollectionSettings())
    with pytest.raises(InvalidRequestError):
        search.stop_query("missing")
