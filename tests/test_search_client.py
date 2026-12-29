import json
import traceback
from datetime import UTC, datetime
from unittest.mock import MagicMock

import httplib2
import pytest
from googleapiclient.errors import HttpError
from pydantic import SecretStr

from youtube_analytics import youtube_client
from youtube_analytics.errors import ApiError, InvalidRequestError, QuotaExceededError
from youtube_analytics.models import CollectionSettings, RequestCounts, SearchQuery
from youtube_analytics.youtube_client import YouTubeClient


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    resource = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=resource))
    monkeypatch.setattr(youtube_client, "sleep", MagicMock())
    return resource


def video(video_id: str = "video-id") -> dict:
    return {
        "id": {"videoId": video_id},
        "snippet": {
            "title": "Название &amp; текст",
            "publishedAt": "2026-11-11T07:00:00+07:00",
            "channelTitle": "unused",
        },
    }


@pytest.mark.parametrize("language", ["ru", "en", "de"])
@pytest.mark.parametrize("order", ["relevance", "date", "viewCount"])
@pytest.mark.parametrize("token", [None, "next"])
def test_search_parameters_and_result_order(service, language, order, token) -> None:
    service.search.return_value.list.return_value.execute.return_value = {
        "items": [video("second"), video("first")],
        "nextPageToken": "following",
    }
    query = SearchQuery(
        query_id="query", language_hint=language, text="два слова | test"
    )
    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.search_videos(query, CollectionSettings(video_order=order), token)
        assert client.request_counts == RequestCounts(search=1)

    assert service.search.return_value.list.call_args.kwargs == {
        "part": "snippet",
        "type": "video",
        "q": query.text,
        "relevanceLanguage": language,
        "order": order,
        "maxResults": 50,
        "fields": "nextPageToken,items(id(videoId),snippet(title,publishedAt))",
        **({"pageToken": token} if token is not None else {}),
    }
    assert [item.video_id for item in page.items] == ["second", "first"]
    assert page.items[0].title == "Название &amp; текст"
    assert page.items[0].published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert page.next_page_token == "following"
    assert "channelTitle" not in page.model_dump_json()
    service.search.return_value.list.return_value.execute.assert_called_once_with(
        num_retries=0
    )


@pytest.mark.parametrize("bound", ["from", "to"])
def test_only_video_period_is_sent_to_search(service, bound) -> None:
    service.search.return_value.list.return_value.execute.return_value = {}
    settings = CollectionSettings.model_validate(
        {
            f"video_published_{bound}": "2026-11-11T07:00:00+07:00",
            "comment_published_from": "2020-01-01T00:00:00Z",
            "comment_published_to": "2021-01-01T00:00:00Z",
        }
    )
    with YouTubeClient(SecretStr("test-key")) as client:
        client.search_videos(
            SearchQuery(query_id="ru", language_hint="ru", text="тест"), settings
        )

    parameters = service.search.return_value.list.call_args.kwargs
    assert parameters.get("publishedAfter") == (
        "2026-11-11T00:00:00Z" if bound == "from" else None
    )
    assert parameters.get("publishedBefore") == (
        "2026-11-11T00:00:00Z" if bound == "to" else None
    )


@pytest.mark.parametrize(
    "response", [{}, {"items": []}, {"items": [], "nextPageToken": "next"}]
)
def test_empty_search_page(service, response) -> None:
    service.search.return_value.list.return_value.execute.return_value = response
    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.search_videos(
            SearchQuery(query_id="ru", language_hint="ru", text="тест"),
            CollectionSettings(),
        )
    assert page.items == ()
    assert page.next_page_token == response.get("nextPageToken")


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {"items": {}},
        {"items": [None]},
        {"items": [{"id": {"channelId": "secret-key"}}]},
        {"items": [video("bad/id")]},
        {
            "items": [
                dict(video(), snippet={"title": "secret-key", "publishedAt": "bad"})
            ]
        },
        {"nextPageToken": ""},
    ],
)
def test_malformed_search_fails_safely_without_retry(service, response) -> None:
    request = service.search.return_value.list.return_value
    request.execute.return_value = response
    with (
        YouTubeClient(SecretStr("secret-key")) as client,
        pytest.raises(ApiError) as caught,
    ):
        client.search_videos(
            SearchQuery(query_id="ru", language_hint="ru", text="тест"),
            CollectionSettings(),
        )
    assert "secret-key" not in "".join(traceback.format_exception(caught.value))
    request.execute.assert_called_once_with(num_retries=0)


def test_search_retries_count_each_attempt(service) -> None:
    request = service.search.return_value.list.return_value
    request.execute.side_effect = [TimeoutError("secret-key"), {"items": [video()]}]
    with YouTubeClient(SecretStr("secret-key")) as client:
        page = client.search_videos(
            SearchQuery(query_id="en", language_hint="en", text="test"),
            CollectionSettings(),
        )
        assert client.request_counts == RequestCounts(search=2)
    assert len(page.items) == 1


def test_search_quota_stops_without_retry(service) -> None:
    request = service.search.return_value.list.return_value
    request.execute.side_effect = HttpError(
        httplib2.Response({"status": 403}),
        json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode(),
        uri="https://example.com?key=secret-key",
    )
    with YouTubeClient(SecretStr("secret-key")) as client:
        with pytest.raises(QuotaExceededError):
            client.search_videos(
                SearchQuery(query_id="en", language_hint="en", text="test"),
                CollectionSettings(),
            )
        assert client.request_counts == RequestCounts(search=1)
    request.execute.assert_called_once_with(num_retries=0)


@pytest.mark.parametrize("token", ["", "   "])
def test_empty_token_does_not_send_request(service, token) -> None:
    with YouTubeClient(SecretStr("test-key")) as client:
        with pytest.raises(InvalidRequestError):
            client.search_videos(
                SearchQuery(query_id="en", language_hint="en", text="test"),
                CollectionSettings(),
                token,
            )
        assert client.request_counts == RequestCounts()
    service.search.assert_not_called()
