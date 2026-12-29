import io
import json
import traceback
from collections.abc import Iterator
from datetime import UTC, datetime
from http.client import HTTPSConnection
from urllib.parse import parse_qs

import pytest

from comment_sources.collection import collect_comment_pages
from comment_sources.contracts import PageReadError, SourceRecord, StopReason
from comment_sources.vk_client import VkCommentsClient
from comment_sources.vk_page_reader import VkCommentPageReader

TOKEN = "vk-test-token+&=secret"
OWNER_ID = -123
POST_ID = 456
COMMENT = {"id": 7, "date": 1_767_225_600, "text": "  Комментарий 🙂\n"}


class SocketStub:
    def __init__(self) -> None:
        self.response: bytes | OSError = b""
        self.responses: Iterator[bytes | OSError] | None = None
        self.connections: list[tuple[str, float]] = []
        self.requests: list[list[bytes]] = []
        self.closed = False

    def sendall(self, data: bytes) -> None:
        self.requests[-1].append(data)

    def makefile(self, mode: str) -> io.BytesIO:
        assert mode == "rb"
        response = self.response if self.responses is None else next(self.responses)
        if isinstance(response, OSError):
            raise response
        return io.BytesIO(response)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def socket_stub(monkeypatch: pytest.MonkeyPatch) -> SocketStub:
    stub = SocketStub()

    def connect(connection: HTTPSConnection) -> None:
        stub.connections.append((connection.host, connection.timeout))
        stub.requests.append([])
        connection.sock = stub  # type: ignore[assignment]

    monkeypatch.setattr(HTTPSConnection, "connect", connect)
    return stub


def response_bytes(body: bytes, *, status: int = 200) -> bytes:
    return (
        f"HTTP/1.1 {status} Test\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii")
        + body
    )


def test_fetches_first_page_with_one_vk_http_request(socket_stub: SocketStub) -> None:
    socket_stub.response = response_bytes(
        json.dumps({"response": {"count": 100, "items": [COMMENT]}}).encode("utf-8")
    )
    client = VkCommentsClient(TOKEN, timeout=2.5)

    (item,) = client.fetch_first_page(owner_id=OWNER_ID, post_id=POST_ID, page_size=20)

    assert socket_stub.connections == [("api.vk.com", 2.5)]
    headers, body = b"".join(socket_stub.requests[0]).split(b"\r\n\r\n", maxsplit=1)
    request_line, *request_headers = headers.split(b"\r\n")
    assert request_line == b"POST /method/wall.getComments HTTP/1.1"
    assert b"Content-Type: application/x-www-form-urlencoded" in request_headers
    assert f"Content-Length: {len(body)}".encode("ascii") in request_headers
    assert TOKEN.encode("ascii") not in headers
    assert parse_qs(body.decode("ascii")) == {
        "access_token": [TOKEN],
        "v": ["5.199"],
        "owner_id": [str(OWNER_ID)],
        "post_id": [str(POST_ID)],
        "offset": ["0"],
        "count": ["20"],
        "sort": ["asc"],
        "preview_length": ["0"],
        "thread_items_count": ["0"],
    }
    assert socket_stub.closed
    assert item.key == "vk_-123_456_7"
    assert item.value.text == COMMENT["text"]
    assert item.published_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert TOKEN not in repr(vars(client))


def page_response(*comment_ids: int, **counters: object) -> bytes:
    payload = {
        "response": {
            "items": [{**COMMENT, "id": key} for key in comment_ids],
            **counters,
        }
    }
    return response_bytes(json.dumps(payload).encode("utf-8"))


def request_form(request: list[bytes]) -> dict[str, list[str]]:
    body = b"".join(request).split(b"\r\n\r\n", maxsplit=1)[1]
    return parse_qs(body.decode("ascii"))


def sliced_vk_pages(
    socket_stub: SocketStub,
    current_ids: list[int],
    *,
    reports_level_count: bool = True,
    fixed_count: int | None = None,
) -> Iterator[bytes]:
    while True:
        form = request_form(socket_stub.requests[-1])
        offset, count = int(form["offset"][0]), int(form["count"][0])
        counters = {"count": len(current_ids)}
        if reports_level_count:
            counters.update(
                count=len(current_ids) + 10, current_level_count=len(current_ids)
            )
        if fixed_count is not None:
            counters["count"] = fixed_count
        yield page_response(*current_ids[offset : offset + count], **counters)


@pytest.mark.parametrize(
    ("updated_ids", "reports_level_count", "fixed_count"),
    [
        ([6, 7, 8, 9, 10, 11, 12], True, None),
        ([8, 9, 10, 11, 12], True, None),
        ([8, 9, 10, 11, 12, 13], True, None),
        ([7, 8, 9, 10, 11, 12, 13], True, None),
        ([7, 8, 9, 10, 11], True, None),
        ([7, 8, 9, 10, 11, 12, 13], False, None),
        ([7, 8, 9, 10, 11], False, None),
        ([7, 8, 9, 10, 11, 12, 13], True, 30),
        ([7, 8, 9, 10, 11], True, 30),
    ],
    ids=[
        "insert-before",
        "delete-before",
        "same-count-shift",
        "append",
        "delete-after",
        "append-count-only",
        "delete-after-count-only",
        "append-fixed-count",
        "delete-after-fixed-count",
    ],
)
def test_changed_vk_comments_leave_scan_incomplete(
    socket_stub: SocketStub,
    updated_ids: list[int],
    reports_level_count: bool,
    fixed_count: int | None,
) -> None:
    current_ids = [7, 8, 9, 10, 11, 12]
    socket_stub.responses = sliced_vk_pages(
        socket_stub,
        current_ids,
        reports_level_count=reports_level_count,
        fixed_count=fixed_count,
    )
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=2
    )
    saved: list[SourceRecord] = []

    def save_page(items: tuple[SourceRecord, ...]) -> None:
        saved.extend(items)
        current_ids[:] = updated_ids

    result = collect_comment_pages(reader, save_page)

    assert result.stop_reason is StopReason.ERROR
    assert result.error is not None
    assert result.error.reason == "vkPageShifted"
    assert result.requests == 2
    assert [record.record_id for record in saved] == ["vk_-123_456_7", "vk_-123_456_8"]
    assert [request_form(request)["offset"] for request in socket_stub.requests] == [
        ["0"],
        ["1"],
    ]
    assert [request_form(request)["count"] for request in socket_stub.requests] == [
        ["2"],
        ["3"],
    ]


def test_changed_count_with_missing_level_count_is_incomplete(
    socket_stub: SocketStub,
) -> None:
    socket_stub.responses = iter(
        (
            page_response(7, 8, count=30, current_level_count=4),
            page_response(8, 9, 10, count=31),
        )
    )
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=2
    )
    saved: list[SourceRecord] = []

    result = collect_comment_pages(reader, saved.extend)

    assert result.stop_reason is StopReason.ERROR
    assert result.error is not None
    assert result.error.reason == "vkPageShifted"
    assert result.requests == 2
    assert [record.record_id for record in saved] == ["vk_-123_456_7", "vk_-123_456_8"]


def test_boundary_check_respects_wire_limit_on_later_pages(
    socket_stub: SocketStub,
) -> None:
    current_ids = list(range(1, 308))
    socket_stub.responses = sliced_vk_pages(socket_stub, current_ids)
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID
    )
    saved: list[SourceRecord] = []

    result = collect_comment_pages(reader, saved.extend)

    assert result.stop_reason is StopReason.EXHAUSTED
    assert result.requests == 4
    assert (
        result.item_counts.received_items
        == result.item_counts.saved_comments
        == len(current_ids)
    )
    assert result.item_counts.duplicate_ids == 0
    assert [record.record_id for record in saved] == [
        f"vk_-123_456_{key}" for key in current_ids
    ]
    forms = [request_form(request) for request in socket_stub.requests]
    assert [form["offset"] for form in forms] == [["0"], ["99"], ["198"], ["297"]]
    assert [form["count"] for form in forms] == [["100"]] * 4


@pytest.mark.parametrize(
    ("first_counters", "second_counters"),
    [
        (
            {"count": 30, "current_level_count": 3},
            {"count": 30, "current_level_count": 3},
        ),
        ({"count": 3}, {"count": 3}),
        ({"count": 30, "current_level_count": 3}, {"count": 30}),
        ({"count": 30}, {"count": 30, "current_level_count": 3}),
        (
            {"count": 30, "current_level_count": 3},
            {"count": 31, "current_level_count": 3},
        ),
    ],
    ids=[
        "level-count",
        "total-count",
        "level-absent-on-second",
        "level-absent-on-first",
        "nested-replies-count-changed",
    ],
)
def test_common_collector_reads_two_vk_pages(
    socket_stub: SocketStub,
    first_counters: dict[str, int],
    second_counters: dict[str, int],
) -> None:
    socket_stub.responses = iter(
        (
            page_response(7, **first_counters),
            page_response(7, 8, 9, **second_counters),
            page_response(**second_counters),
        )
    )
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=2
    )
    saved: list[SourceRecord] = []

    result = collect_comment_pages(reader, saved.extend)

    assert result.stop_reason is StopReason.EXHAUSTED
    assert result.requests == 2
    assert result.item_counts.saved_comments == 3
    assert result.item_counts.received_items == 3
    assert result.item_counts.duplicate_ids == 0
    assert [record.record_id for record in saved] == [
        "vk_-123_456_7",
        "vk_-123_456_8",
        "vk_-123_456_9",
    ]
    forms = [request_form(request) for request in socket_stub.requests]
    assert [form["offset"] for form in forms] == [["0"], ["0"]]
    assert [form["count"] for form in forms] == [["2"], ["3"]]
    assert all(
        form["owner_id"] == [str(OWNER_ID)] and form["post_id"] == [str(POST_ID)]
        for form in forms
    )


def test_empty_first_page_with_zero_count_is_exhausted(socket_stub: SocketStub) -> None:
    socket_stub.response = page_response(count=0)
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID
    )

    page = reader.fetch_page(None)

    assert page.items == ()
    assert page.next_page_token is None
    assert len(socket_stub.requests) == 1


@pytest.mark.parametrize(
    ("second_response", "reason", "code"),
    [
        (response_bytes(b"not JSON", status=503), "vkHttpError", 503),
        (page_response(count=3), "vkInconsistentPage", None),
        (page_response(count=1), "vkInconsistentPage", None),
    ],
    ids=["http", "empty-with-more", "empty-with-count-equal-to-offset"],
)
def test_error_on_second_page_keeps_first_page_and_leaves_scan_incomplete(
    socket_stub: SocketStub, second_response: bytes, reason: str, code: int | None
) -> None:
    socket_stub.responses = iter((page_response(7, count=3), second_response))
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=1
    )
    saved: list[SourceRecord] = []

    result = collect_comment_pages(reader, saved.extend)

    assert result.stop_reason is StopReason.ERROR
    assert result.requests == 2
    assert result.error is not None
    assert (result.error.reason, result.error.code) == (reason, code)
    assert [record.record_id for record in saved] == ["vk_-123_456_7"]


@pytest.mark.parametrize(
    ("first_ids", "second_ids"),
    [((7,), (7, 7)), ((7, 8), (8, 7, 9))],
    ids=["repeated-page", "overlapping-pages"],
)
def test_repeated_vk_comments_cannot_complete_scan(
    socket_stub: SocketStub, first_ids: tuple[int, ...], second_ids: tuple[int, ...]
) -> None:
    socket_stub.responses = iter(
        (
            page_response(*first_ids, count=2 * len(first_ids)),
            page_response(*second_ids, count=2 * len(first_ids)),
        )
    )
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN),
        owner_id=OWNER_ID,
        post_id=POST_ID,
        page_size=len(first_ids),
    )
    saved: list[SourceRecord] = []

    result = collect_comment_pages(reader, saved.extend)

    assert result.stop_reason is StopReason.ERROR
    assert result.requests == 2
    assert result.error is not None
    assert result.error.reason == "vkOverlappingPage"
    assert [record.record_id for record in saved] == [
        f"vk_-123_456_{key}" for key in first_ids
    ]


def test_duplicates_within_vk_page_are_rejected(socket_stub: SocketStub) -> None:
    socket_stub.response = page_response(7, 7, count=2)
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=2
    )

    with pytest.raises(PageReadError) as caught:
        reader.fetch_page(None)

    assert caught.value.reason == "vkOverlappingPage"


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (page_response(7), "invalidVkPage"),
        (page_response(7, current_level_count=1), "invalidVkPage"),
        (page_response(7, count="1", current_level_count=1), "invalidVkPage"),
        (page_response(7, count=-1, current_level_count=1), "invalidVkPage"),
        (page_response(7, count=1, current_level_count=2), "invalidVkPage"),
        (page_response(7, count=1, current_level_count=True), "invalidVkPage"),
        (page_response(7, count=-1), "invalidVkPage"),
        (page_response(7, count=0), "vkInconsistentPage"),
        (page_response(7, 8, count=2), "vkInconsistentPage"),
        (page_response(count=2), "vkInconsistentPage"),
    ],
    ids=[
        "missing-count",
        "missing-total-count",
        "string-total-count",
        "negative-total-count",
        "level-count-above-total",
        "bool-count",
        "negative-count",
        "beyond-total",
        "beyond-page-size",
        "no-progress",
    ],
)
def test_reader_rejects_invalid_page_metadata(
    socket_stub: SocketStub, response: bytes, reason: str
) -> None:
    socket_stub.response = response
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID, page_size=1
    )

    with pytest.raises(PageReadError) as caught:
        reader.fetch_page(None)

    assert caught.value.reason == reason


@pytest.mark.parametrize(
    "token",
    [
        "",
        "2",
        'vk-offset:[0,2,null,["key"]]',
        'vk-offset:[-1,2,null,["key"]]',
        'vk-offset:[true,2,null,["key"]]',
        'vk-offset:[2,2,null,["key"]]',
        'vk-offset:[1,3,1,["key"]]',
        'vk-offset:[1,2,3,["key"]]',
        "vk-offset:[1,2,null,[]]",
        "vk-offset:[1,2,null,[7]]",
        'vk-offset:[1,2,["key"]]',
    ],
)
def test_bad_continuation_does_not_open_connection(
    socket_stub: SocketStub, token: str
) -> None:
    reader = VkCommentPageReader(
        VkCommentsClient(TOKEN), owner_id=OWNER_ID, post_id=POST_ID
    )

    with pytest.raises(PageReadError) as caught:
        reader.fetch_page(token)

    assert caught.value.reason == "invalidVkPageToken"
    assert not socket_stub.connections


@pytest.mark.parametrize(
    ("body", "status", "reason", "code"),
    [
        (b"not JSON " + TOKEN.encode(), 503, "vkHttpError", 503),
        (b"not JSON " + TOKEN.encode(), 200, "vkInvalidJson", None),
        (b"\x80", 200, "vkInvalidJson", None),
        (b'{"response": {"count": NaN, "items": []}}', 200, "vkInvalidJson", None),
        (b'{"response": {"count": Infinity, "items": []}}', 200, "vkInvalidJson", None),
        (
            b'{"response": {"count": -Infinity, "items": []}}',
            200,
            "vkInvalidJson",
            None,
        ),
        (b'{"response": {"count": 10}}', 200, "invalidVkPage", None),
        (
            json.dumps(
                {
                    "error": {
                        "error_code": 5,
                        "request_params": [{"key": "access_token", "value": TOKEN}],
                    }
                }
            ).encode(),
            200,
            "vkApiError",
            5,
        ),
    ],
    ids=["http", "json", "encoding", "nan", "inf", "negative-inf", "shape", "vk"],
)
def test_distinguishes_response_errors_without_leaking_token(
    socket_stub: SocketStub,
    caplog: pytest.LogCaptureFixture,
    body: bytes,
    status: int,
    reason: str,
    code: int | None,
) -> None:
    socket_stub.response = response_bytes(body, status=status)

    with pytest.raises(PageReadError) as caught:
        VkCommentsClient(TOKEN).fetch_first_page(owner_id=OWNER_ID, post_id=POST_ID)

    error = caught.value
    assert (error.reason, error.code) == (reason, code)
    assert error.__context__ is None
    assert TOKEN not in "".join(traceback.format_exception(error))
    assert TOKEN not in caplog.text
    assert len(socket_stub.connections) == 1
    assert socket_stub.closed


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (TimeoutError(TOKEN), "vkTimeout"),
        (OSError(TOKEN), "vkTransportError"),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n{}", "vkTransportError"),
    ],
    ids=["timeout", "socket", "truncated-body"],
)
def test_distinguishes_transport_errors_without_retrying(
    socket_stub: SocketStub, response: bytes | OSError, reason: str
) -> None:
    socket_stub.response = response

    with pytest.raises(PageReadError) as caught:
        VkCommentsClient(TOKEN).fetch_first_page(owner_id=OWNER_ID, post_id=POST_ID)

    error = caught.value
    assert error.reason == reason
    assert error.code is None
    assert error.__context__ is None
    assert TOKEN not in "".join(traceback.format_exception(error))
    assert len(socket_stub.connections) == 1
    assert socket_stub.closed


def test_does_not_follow_redirect(socket_stub: SocketStub) -> None:
    socket_stub.response = (
        b"HTTP/1.1 307 Temporary Redirect\r\n"
        b"Location: https://example.invalid/elsewhere\r\nContent-Length: 0\r\n\r\n"
    )

    with pytest.raises(PageReadError) as caught:
        VkCommentsClient(TOKEN).fetch_first_page(owner_id=OWNER_ID, post_id=POST_ID)

    assert (caught.value.reason, caught.value.code) == ("vkHttpError", 307)
    assert len(socket_stub.connections) == 1


def test_vk_request_stays_out_of_http_debug_output(
    socket_stub: SocketStub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(HTTPSConnection, "debuglevel", 1)
    socket_stub.response = response_bytes(b'{"response": {"items": []}}')

    assert (
        VkCommentsClient(TOKEN).fetch_first_page(owner_id=OWNER_ID, post_id=POST_ID)
        == ()
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("owner_id", "post_id", "page_size"),
    [
        (0, POST_ID, 100),
        (OWNER_ID, 0, 100),
        (OWNER_ID, POST_ID, True),
        (OWNER_ID, POST_ID, 101),
    ],
)
def test_invalid_query_does_not_open_connection(
    socket_stub: SocketStub, owner_id: int, post_id: int, page_size: int
) -> None:
    with pytest.raises(ValueError):
        VkCommentsClient(TOKEN).fetch_first_page(
            owner_id=owner_id, post_id=post_id, page_size=page_size
        )

    assert not socket_stub.connections


@pytest.mark.parametrize(
    ("access_token", "timeout"), [(" ", 10), (TOKEN, 0), (TOKEN, float("inf"))]
)
def test_requires_access_token_and_finite_positive_timeout(
    access_token: str, timeout: float
) -> None:
    with pytest.raises(ValueError):
        VkCommentsClient(access_token, timeout=timeout)
