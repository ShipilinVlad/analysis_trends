import traceback
from datetime import UTC, datetime

import pytest

from comment_sources.contracts import PageReadError, StopReason
from comment_sources.vk_comments import parse_vk_comment_page
from youtube_analytics.preprocessing.sources.base import SourceRecord

PUBLISHED_AT = datetime(2026, 1, 1, tzinfo=UTC)
VK_TIMESTAMP = 1_767_225_600
TEXT = '  Отличный пост 😀\n"Цитата"  '
VK_COMMENT = {"id": 7, "from_id": 55, "date": VK_TIMESTAMP, "text": TEXT}
PRIVATE_VALUE = "test-secret-not-for-diagnostics"


def test_converts_one_wall_comment_to_the_shared_page() -> None:
    response = {"response": {"count": 1, "items": [VK_COMMENT]}}

    page = parse_vk_comment_page(
        response, owner_id=-123, post_id=456, next_page_token=None
    )

    (item,) = page.items
    assert item.key == "vk_-123_456_7"
    assert item.published_at == PUBLISHED_AT
    assert item.published_at.tzinfo is UTC
    assert item.value == SourceRecord(
        record_id="vk_-123_456_7",
        group_id="vk_-123_456",
        text=TEXT,
        published_at=PUBLISHED_AT,
    )
    assert page.next_page_token is None
    assert not page.invalid_records


def test_same_local_id_on_a_different_post_has_its_own_key() -> None:
    response = {"response": {"count": 1, "items": [VK_COMMENT]}}
    first = parse_vk_comment_page(
        response, owner_id=-123, post_id=456, next_page_token="vk-position:next"
    )
    another_post = parse_vk_comment_page(
        response, owner_id=-123, post_id=457, next_page_token=None
    )
    another_owner = parse_vk_comment_page(
        response, owner_id=-124, post_id=456, next_page_token=None
    )

    assert (
        len({page.items[0].key for page in (first, another_post, another_owner)}) == 3
    )
    assert first.next_page_token == "vk-position:next"


def test_preserves_every_comment_in_page_order() -> None:
    response = {
        "response": {
            "count": 3,
            "items": [
                VK_COMMENT,
                {**VK_COMMENT, "id": 3, "date": VK_TIMESTAMP + 2},
                {**VK_COMMENT, "id": 5, "date": VK_TIMESTAMP + 1},
            ],
        }
    }

    page = parse_vk_comment_page(
        response, owner_id=-123, post_id=456, next_page_token=None
    )

    assert [item.key for item in page.items] == [
        "vk_-123_456_7",
        "vk_-123_456_3",
        "vk_-123_456_5",
    ]


def test_vk_error_keeps_its_code_without_exposing_response_data() -> None:
    payload = {
        "response": {"items": [VK_COMMENT]},
        "error": {
            "error_code": 5,
            "error_msg": PRIVATE_VALUE,
            "request_params": [{"key": "access_token", "value": PRIVATE_VALUE}],
        },
    }

    with pytest.raises(PageReadError) as error:
        parse_vk_comment_page(payload, owner_id=-123, post_id=456, next_page_token=None)

    assert error.value.code == 5
    assert error.value.reason == "vkApiError"
    assert error.value.stop_reason == StopReason.ERROR
    assert error.value.__context__ is None
    assert PRIVATE_VALUE not in str(error.value)
    assert PRIVATE_VALUE not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    "payload",
    [
        {"response": {"count": 1}},
        {"response": {"items": [VK_COMMENT]}, "error": {"error_code": True}},
        {"response": {"items": [{**VK_COMMENT, "id": True}]}},
        {"response": {"items": [{**VK_COMMENT, "date": "1767225600"}]}},
        {"response": {"items": [{**VK_COMMENT, "date": 10**30}]}},
        {"response": {"items": [{**VK_COMMENT, "text": "\ud800"}]}},
        {"response": {"items": [{**VK_COMMENT, "text": [PRIVATE_VALUE]}]}},
    ],
)
def test_malformed_vk_response_cannot_be_read_as_a_successful_page(
    payload: object,
) -> None:
    with pytest.raises(PageReadError) as error:
        parse_vk_comment_page(payload, owner_id=-123, post_id=456, next_page_token=None)

    assert error.value.reason == "invalidVkPage"
    assert error.value.code is None
    assert error.value.stop_reason == StopReason.ERROR
    assert error.value.__context__ is None
    assert PRIVATE_VALUE not in str(error.value)
    assert PRIVATE_VALUE not in "".join(traceback.format_exception(error.value))
