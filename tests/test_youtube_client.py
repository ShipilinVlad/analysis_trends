import json
import traceback
from datetime import UTC, datetime
from unittest.mock import MagicMock

import httplib2
import pytest
from googleapiclient.errors import HttpError
from pydantic import SecretStr

from youtube_analytics import youtube_client
from youtube_analytics.errors import (
    AccessError,
    ApiError,
    InvalidRequestError,
    QuotaExceededError,
    TemporaryApiError,
    VideoUnavailableError,
)
from youtube_analytics.youtube_client import YouTubeClient


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(youtube_client, "sleep", MagicMock())
    resource = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=resource))
    return resource


@pytest.fixture
def response() -> dict:
    return {
        "nextPageToken": "next-page",
        "items": [
            {
                "id": "thread-id",
                "snippet": {
                    "videoId": "video-id",
                    "totalReplyCount": 125,
                    "topLevelComment": {
                        "id": "comment-id",
                        "snippet": {
                            "textDisplay": '  Текст 😀\n"цитата"  ',
                            "publishedAt": "2026-11-11T07:00:00+07:00",
                            "updatedAt": "2026-11-11T00:00:00Z",
                            "authorDisplayName": "unused",
                        },
                    },
                },
            }
        ],
    }


def test_build_uses_local_discovery_and_30_second_timeout(service: MagicMock) -> None:
    with YouTubeClient(SecretStr("test-key")):
        arguments = youtube_client.build.call_args
        assert arguments.args == ("youtube", "v3")
        assert arguments.kwargs["http"].timeout == 30
        assert arguments.kwargs["static_discovery"] is True
        assert arguments.kwargs["num_retries"] == 0
        assert arguments.kwargs["developerKey"] == "test-key"
    service.close.assert_called_once()


@pytest.mark.parametrize("page_token", [None, "previous-page"])
def test_fetches_and_normalizes_one_page(
    service: MagicMock, response: dict, page_token: str | None
) -> None:
    service.commentThreads.return_value.list.return_value.execute.return_value = (
        response
    )
    before = datetime.now(UTC)

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_comment_threads("video-id", page_token)

    after = datetime.now(UTC)
    parameters = service.commentThreads.return_value.list.call_args.kwargs
    assert parameters["videoId"] == "video-id"
    assert parameters["part"] == "snippet"
    assert parameters["order"] == "time"
    assert parameters["maxResults"] == 100
    assert parameters["textFormat"] == "plainText"
    assert "nextPageToken" in parameters["fields"]
    assert "author" not in parameters["fields"]
    assert parameters.get("pageToken") == page_token
    if page_token is None:
        assert "pageToken" not in parameters
    service.commentThreads.return_value.list.return_value.execute.assert_called_once_with(
        num_retries=0
    )
    assert len(page.items) == 1
    assert page.next_page_token == "next-page"
    thread = page.items[0]
    assert thread.total_reply_count == 125
    assert thread.comment.comment_id == "comment-id"
    assert thread.comment.parent_id is None
    assert thread.comment.text == '  Текст 😀\n"цитата"  '
    assert thread.comment.published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert before <= thread.comment.collected_at <= after
    assert "authorDisplayName" not in thread.comment.model_dump_json()


@pytest.mark.parametrize(
    "response", [{}, {"items": []}, {"nextPageToken": "next-page"}]
)
def test_empty_page_does_not_invent_comments(
    service: MagicMock, response: dict
) -> None:
    service.commentThreads.return_value.list.return_value.execute.return_value = (
        response
    )

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_comment_threads("video-id")

    assert page.items == ()
    assert page.next_page_token == response.get("nextPageToken")


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (403, "commentsDisabled", VideoUnavailableError),
        (404, "videoNotFound", VideoUnavailableError),
        (403, "quotaExceeded", QuotaExceededError),
        (403, "dailyLimitExceeded", QuotaExceededError),
        (403, "forbidden", AccessError),
        (401, "unauthorized", AccessError),
        (400, "invalidPageToken", InvalidRequestError),
        (429, "rateLimitExceeded", TemporaryApiError),
        (503, "backendError", TemporaryApiError),
        (418, "unknown", ApiError),
    ],
)
def test_http_errors_are_classified_without_exposing_key(
    service: MagicMock, status: int, reason: str, expected: type[ApiError]
) -> None:
    content = json.dumps(
        {"error": {"errors": [{"reason": reason}], "message": "secret-test-key"}}
    ).encode()
    error = HttpError(
        httplib2.Response({"status": status}),
        content,
        uri="https://example.com?key=secret-test-key",
    )
    service.commentThreads.return_value.list.return_value.execute.side_effect = error

    with (
        pytest.raises(expected) as caught,
        YouTubeClient(SecretStr("secret-test-key")) as client,
    ):
        client.fetch_comment_threads("video-id")

    assert "secret-test-key" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.code == status
    assert caught.value.reason is not None
    service.close.assert_called_once()


def test_non_json_http_error_is_safe(service: MagicMock) -> None:
    error = HttpError(httplib2.Response({"status": 503}), b"secret-test-key")
    service.commentThreads.return_value.list.return_value.execute.side_effect = error

    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(TemporaryApiError) as caught,
    ):
        client.fetch_comment_threads("video-id")

    assert "secret-test-key" not in str(caught.value)


def test_network_failure_is_safe(service: MagicMock) -> None:
    service.commentThreads.return_value.list.return_value.execute.side_effect = (
        TimeoutError("secret-test-key")
    )

    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(TemporaryApiError) as caught,
    ):
        client.fetch_comment_threads("video-id")

    assert "secret-test-key" not in str(caught.value)


@pytest.mark.parametrize(
    "payload", [None, {"items": None}, {"items": {}}, {"nextPageToken": {"bad": 1}}]
)
def test_rejects_malformed_response(service: MagicMock, payload: object) -> None:
    service.commentThreads.return_value.list.return_value.execute.return_value = payload

    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(ApiError, match="некорректные данные"),
    ):
        client.fetch_comment_threads("video-id")


def test_diagnoses_item_for_different_video(service: MagicMock, response: dict) -> None:
    response["items"][0]["snippet"]["videoId"] = "different-video"
    service.commentThreads.return_value.list.return_value.execute.return_value = (
        response
    )

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_comment_threads("video-id")

    assert page.items == ()
    assert len(page.invalid_records) == 1
    assert page.invalid_records[0].fields["video_id"] == "different-video"
    assert any(issue.code == "mismatch" for issue in page.invalid_records[0].issues)


def test_missing_key_does_not_build_client(service: MagicMock) -> None:
    with pytest.raises(AccessError):
        YouTubeClient(SecretStr("   "))

    youtube_client.build.assert_not_called()


@pytest.mark.parametrize(("video_id", "page_token"), [("", None), ("video-id", "")])
def test_invalid_parameters_do_not_send_request(
    service: MagicMock, video_id: str, page_token: str | None
) -> None:
    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(InvalidRequestError),
    ):
        client.fetch_comment_threads(video_id, page_token)

    service.commentThreads.assert_not_called()
