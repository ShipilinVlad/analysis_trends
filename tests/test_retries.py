import gzip
import io
import json
import traceback
from http.client import BadStatusLine, HTTPResponse
from pathlib import Path
from unittest.mock import MagicMock

import httplib2
import pytest
from googleapiclient.errors import HttpError
from pydantic import SecretStr

from youtube_analytics import youtube_client
from youtube_analytics.errors import (
    AccessError,
    InvalidRequestError,
    QuotaExceededError,
    TemporaryApiError,
)
from youtube_analytics.models import CollectionSettings, RequestCounts
from youtube_analytics.runner import run_video_collection
from youtube_analytics.transport import SingleAttemptHttp
from youtube_analytics.youtube_client import YouTubeClient


def http_error(status: int, reason: str = "backendError") -> HttpError:
    return HttpError(
        httplib2.Response({"status": status}),
        json.dumps(
            {"error": {"errors": [{"reason": reason}], "message": "secret-test-key"}}
        ).encode(),
        uri="https://example.com?key=secret-test-key",
    )


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch):
    resource = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=resource))
    monkeypatch.setattr(youtube_client, "sleep", MagicMock())
    monkeypatch.setattr(youtube_client, "uniform", MagicMock(return_value=0.5))
    return resource


def parent_page() -> dict:
    return {
        "items": [
            {
                "snippet": {
                    "videoId": "video",
                    "totalReplyCount": 1,
                    "topLevelComment": {
                        "id": "parent",
                        "snippet": {
                            "textDisplay": "",
                            "publishedAt": "2026-11-11T00:00:00Z",
                            "updatedAt": "2026-11-11T00:00:00Z",
                        },
                    },
                }
            }
        ]
    }


def reply_page() -> dict:
    return {
        "items": [
            {
                "id": "reply",
                "snippet": {
                    "parentId": "parent",
                    "textDisplay": "   ",
                    "publishedAt": "2026-11-11T00:00:00Z",
                    "updatedAt": "2026-11-11T00:00:00Z",
                },
            }
        ]
    }


@pytest.mark.parametrize(
    "failure",
    [
        http_error(429),
        http_error(503),
        TimeoutError("secret-test-key"),
        BadStatusLine("secret-test-key"),
    ],
)
def test_transient_failure_is_retried_then_succeeds(
    service, failure: Exception
) -> None:
    request = service.commentThreads.return_value.list.return_value
    request.execute.side_effect = [failure, {"items": []}]

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_comment_threads("video")
        assert client.request_counts == RequestCounts(top_level_comments=2)

    assert page.items == ()
    assert request.execute.call_count == 2
    assert all(
        call.kwargs == {"num_retries": 0} for call in request.execute.call_args_list
    )
    youtube_client.sleep.assert_called_once_with(1.5)
    youtube_client.uniform.assert_called_once_with(0, 1)


def test_attempt_limit_and_delays_are_exact_and_error_is_safe(service) -> None:
    request = service.commentThreads.return_value.list.return_value
    request.execute.side_effect = http_error(503)

    with (
        YouTubeClient(SecretStr("secret-test-key")) as client,
        pytest.raises(TemporaryApiError) as error,
    ):
        client.fetch_comment_threads("video")

    assert request.execute.call_count == 5
    assert client.request_counts.top_level_comments == 5
    assert [call.args[0] for call in youtube_client.sleep.call_args_list] == [
        1.5,
        2.5,
        4.5,
        8.5,
    ]
    assert "secret-test-key" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (400, "invalidPageToken", InvalidRequestError),
        (401, "unauthorized", AccessError),
        (403, "forbidden", AccessError),
        (403, "quotaExceeded", QuotaExceededError),
        (403, "dailyLimitExceeded", QuotaExceededError),
    ],
)
def test_permanent_failure_does_not_retry(
    service, status: int, reason: str, expected: type[Exception]
) -> None:
    request = service.commentThreads.return_value.list.return_value
    request.execute.side_effect = http_error(status, reason)

    with YouTubeClient(SecretStr("test-key")) as client, pytest.raises(expected):
        client.fetch_comment_threads("video")

    request.execute.assert_called_once_with(num_retries=0)
    youtube_client.sleep.assert_not_called()
    assert client.request_counts.top_level_comments == 1


def test_item_validation_errors_are_not_retried(service) -> None:
    request = service.comments.return_value.list.return_value
    request.execute.return_value = {"items": [None]}

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_replies("video", "parent")

    assert len(page.invalid_records) == 1
    request.execute.assert_called_once_with(num_retries=0)
    youtube_client.sleep.assert_not_called()


def test_retried_parent_and_reply_attempts_are_in_run_report(
    service, tmp_path: Path
) -> None:
    service.commentThreads.return_value.list.return_value.execute.side_effect = [
        http_error(503),
        parent_page(),
    ]
    service.comments.return_value.list.return_value.execute.side_effect = [
        TimeoutError(),
        http_error(429),
        reply_page(),
    ]

    with YouTubeClient(SecretStr("test-key")) as client:
        report = run_video_collection(
            client, "video", CollectionSettings(output_dir=tmp_path)
        )

    assert report.status == "completed"
    assert report.counters.requests == RequestCounts(
        videos=1, top_level_comments=2, replies=3
    )
    assert report.counters.top_level_comments == report.counters.replies == 1
    assert report.counters.item_counts.received_items == 2
    assert report.errors == ()


def test_exhausted_reply_retries_preserve_parent_and_report_five_attempts(
    service, tmp_path: Path
) -> None:
    service.commentThreads.return_value.list.return_value.execute.return_value = (
        parent_page()
    )
    service.comments.return_value.list.return_value.execute.side_effect = http_error(
        503
    )

    with YouTubeClient(SecretStr("test-key")) as client:
        report = run_video_collection(
            client, "video", CollectionSettings(output_dir=tmp_path)
        )

    assert report.status == "partial"
    assert report.counters.requests == RequestCounts(
        videos=1, top_level_comments=1, replies=5
    )
    assert report.counters.top_level_comments == 1
    assert report.operations[1].stop_reason == "error"
    assert report.errors[0].parent_id == "parent"


def test_reused_client_counts_only_attempts_of_current_run(
    service, tmp_path: Path
) -> None:
    request = service.commentThreads.return_value.list.return_value
    request.execute.side_effect = [http_error(503), {"items": []}, {"items": []}]

    with YouTubeClient(SecretStr("test-key")) as client:
        client.fetch_comment_threads("previous")
        report = run_video_collection(
            client, "video", CollectionSettings(output_dir=tmp_path)
        )
        assert client.request_counts.top_level_comments == 3

    assert report.counters.requests.top_level_comments == 1


@pytest.mark.parametrize(
    "error", [TimeoutError(), OSError(), BadStatusLine("stale connection")]
)
def test_transport_sends_once_without_library_retry(error: Exception) -> None:
    connection = MagicMock()
    connection.sock = object()
    connection.getresponse.side_effect = error
    previous_retries = httplib2.RETRIES

    with pytest.raises(type(error)):
        SingleAttemptHttp()._conn_request(connection, "/", "GET", None, {})

    connection.request.assert_called_once()
    connection.getresponse.assert_called_once()
    connection.close.assert_called_once()
    assert httplib2.RETRIES == previous_retries


def test_transport_keeps_timeout_and_disables_redirects() -> None:
    transport = SingleAttemptHttp()
    assert transport.timeout == 30
    assert transport.follow_redirects is False


def test_real_google_client_and_transport_send_exactly_two_requests_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def response(status: int, payload: dict) -> HTTPResponse:
        content = gzip.compress(json.dumps(payload).encode())
        wire = (
            f"HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nContent-Length: {len(content)}\r\n\r\n".encode()
            + content
        )
        socket = MagicMock()
        socket.makefile.return_value = io.BytesIO(wire)
        result = HTTPResponse(socket)
        result.begin()
        return result

    connection = MagicMock()
    connection.sock = object()
    connection.getresponse.side_effect = [
        response(503, {"error": {"errors": [{"reason": "backendError"}]}}),
        response(200, {"items": []}),
    ]
    monkeypatch.setattr(youtube_client, "sleep", MagicMock())
    monkeypatch.setattr(youtube_client, "uniform", MagicMock(return_value=0))

    with YouTubeClient(SecretStr("test-key")) as client:
        connections = MagicMock()
        connections.get.return_value = connection
        connections.values.return_value = [connection]
        client._service._http.connections = connections
        page = client.fetch_comment_threads("video")
        assert client.request_counts.top_level_comments == 2

    assert page.items == ()
    assert connection.request.call_count == 2
    assert connection.getresponse.call_count == 2
    youtube_client.sleep.assert_called_once_with(1)
