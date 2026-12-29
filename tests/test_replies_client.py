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
    ApiError,
    CommentUnavailableError,
    InvalidRequestError,
)
from youtube_analytics.models import InvalidRecord, Operation
from youtube_analytics.youtube_client import YouTubeClient


def raw_reply(identifier: str = "reply", text: object = "Текст 😀") -> dict:
    return {
        "id": identifier,
        "snippet": {
            "parentId": "parent",
            "textDisplay": text,
            "publishedAt": "2026-11-11T07:00:00+07:00",
            "updatedAt": "2026-11-11T00:00:00Z",
            "authorDisplayName": "unused-author",
        },
    }


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    resource = MagicMock()
    monkeypatch.setattr(youtube_client, "build", MagicMock(return_value=resource))
    return resource


@pytest.mark.parametrize("page_token", [None, "previous"])
@pytest.mark.parametrize(
    "text", ["", "   ", "😀", "Реклама https://example.com\nтекст"]
)
def test_fetches_reply_page_with_exact_text_and_parent_context(
    service: MagicMock, page_token: str | None, text: str
) -> None:
    service.comments.return_value.list.return_value.execute.return_value = {
        "items": [raw_reply(text=text)],
        "nextPageToken": "next",
    }
    before = datetime.now(UTC)

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_replies("video", "parent", page_token)

    parameters = service.comments.return_value.list.call_args.kwargs
    assert parameters["parentId"] == "parent"
    assert parameters["maxResults"] == 100
    assert parameters["textFormat"] == "plainText"
    assert parameters["part"] == "snippet"
    assert (
        "id" not in parameters
        and "videoId" not in parameters
        and "order" not in parameters
    )
    assert "author" not in parameters["fields"]
    assert (
        "parentId" in parameters["fields"] and "nextPageToken" in parameters["fields"]
    )
    assert parameters.get("pageToken") == page_token
    if page_token is None:
        assert "pageToken" not in parameters
    service.comments.return_value.list.return_value.execute.assert_called_once_with(
        num_retries=0
    )
    service.commentThreads.assert_not_called()
    assert page.next_page_token == "next"
    assert page.invalid_records == ()
    reply = page.items[0]
    assert reply.comment_id == "reply"
    assert reply.video_id == "video" and reply.parent_id == "parent"
    assert reply.text == text
    assert reply.published_at == datetime(2026, 11, 11, tzinfo=UTC)
    assert before <= reply.collected_at <= datetime.now(UTC)
    assert "unused-author" not in reply.model_dump_json()


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("parentId", "different-parent", "mismatch"),
        ("parentId", None, "mismatch"),
        ("parentId", 123, "invalid_type"),
        ("publishedAt", "invalid-date", "invalid_datetime"),
        ("updatedAt", 12345, "invalid_type"),
        ("textDisplay", None, "invalid_type"),
        ("textDisplay", {"key": "secret-test-key"}, "invalid_type"),
        ("videoId", "different-video", "mismatch"),
    ],
)
def test_invalid_reply_is_separated_from_valid_neighbors(
    service: MagicMock, field: str, value: object, code: str
) -> None:
    bad = raw_reply("invalid")
    bad["snippet"][field] = value
    service.comments.return_value.list.return_value.execute.return_value = {
        "items": [raw_reply("one", ""), bad, raw_reply("two", "   ")],
        "nextPageToken": "next",
    }

    with YouTubeClient(SecretStr("secret-test-key")) as client:
        page = client.fetch_replies("video", "parent")

    assert [item.comment_id for item in page.items] == ["one", "two"]
    assert page.next_page_token == "next"
    assert len(page.invalid_records) == 1
    invalid = page.invalid_records[0]
    assert invalid.operation == Operation.REPLIES
    assert invalid.parent_id == "parent" and invalid.video_id == "video"
    assert invalid.item_index == 1
    expected_field = {"parentId": "parent_id", "videoId": "video_id"}.get(field, field)
    assert any(
        issue.field == expected_field and issue.code == code for issue in invalid.issues
    )
    assert "secret-test-key" not in invalid.model_dump_json()
    assert "unused-author" not in invalid.model_dump_json()


@pytest.mark.parametrize(
    "field", ["id", "parentId", "textDisplay", "publishedAt", "updatedAt"]
)
def test_missing_required_reply_fields_are_not_filled(
    service: MagicMock, field: str
) -> None:
    raw = raw_reply()
    del (raw if field == "id" else raw["snippet"])[field]
    service.comments.return_value.list.return_value.execute.return_value = {
        "items": [raw]
    }

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_replies("video", "parent")

    assert page.items == ()
    invalid = page.invalid_records[0]
    expected_field = {"id": "comment_id", "parentId": "parent_id"}.get(field, field)
    assert expected_field not in invalid.fields
    assert any(
        issue.field == expected_field and issue.code == "missing"
        for issue in invalid.issues
    )


def test_page_with_only_invalid_replies_keeps_continuation(service: MagicMock) -> None:
    service.comments.return_value.list.return_value.execute.return_value = {
        "items": [None, {"snippet": {}}],
        "nextPageToken": "next",
    }

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_replies("video", "parent")

    assert page.items == ()
    assert len(page.invalid_records) == 2
    assert all(isinstance(record, InvalidRecord) for record in page.invalid_records)
    assert page.next_page_token == "next"


@pytest.mark.parametrize("payload", [{}, {"items": []}])
def test_empty_reply_page_is_valid(service: MagicMock, payload: dict) -> None:
    service.comments.return_value.list.return_value.execute.return_value = payload

    with YouTubeClient(SecretStr("test-key")) as client:
        page = client.fetch_replies("video", "parent")

    assert page.items == () and page.invalid_records == ()
    assert page.next_page_token is None


@pytest.mark.parametrize(
    "payload", [None, {"items": None}, {"items": {}}, {"nextPageToken": {}}]
)
def test_invalid_reply_envelope_remains_api_error(
    service: MagicMock, payload: object
) -> None:
    service.comments.return_value.list.return_value.execute.return_value = payload

    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(ApiError, match="некорректные данные ответов"),
    ):
        client.fetch_replies("video", "parent")


def test_missing_parent_is_reported_without_exposing_key(service: MagicMock) -> None:
    service.comments.return_value.list.return_value.execute.side_effect = HttpError(
        httplib2.Response({"status": 404}),
        json.dumps(
            {
                "error": {
                    "errors": [{"reason": "commentNotFound"}],
                    "message": "secret-test-key",
                }
            }
        ).encode(),
        uri="https://example.com?key=secret-test-key",
    )

    with (
        YouTubeClient(SecretStr("secret-test-key")) as client,
        pytest.raises(CommentUnavailableError) as error,
    ):
        client.fetch_replies("video", "parent")

    assert error.value.code == 404 and error.value.reason == "commentNotFound"
    assert "secret-test-key" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    ("video_id", "parent_id", "page_token"),
    [
        ("", "parent", None),
        ("video", "", None),
        ("video", "bad parent", None),
        ("video", "parent", ""),
    ],
)
def test_invalid_parameters_do_not_request_replies(
    service: MagicMock, video_id: str, parent_id: str, page_token: str | None
) -> None:
    with (
        YouTubeClient(SecretStr("test-key")) as client,
        pytest.raises(InvalidRequestError),
    ):
        client.fetch_replies(video_id, parent_id, page_token)

    service.comments.assert_not_called()
