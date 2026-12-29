import traceback

import pytest

from youtube_analytics.errors import InvalidRequestError
from youtube_analytics.video_input import parse_video_id, parse_video_ids


@pytest.mark.parametrize(
    "value",
    [
        "e_fYtlqpqjs",
        "  e_fYtlqpqjs  ",
        "AbC_12-xyZ9",
        "https://www.youtube.com/watch?v=e_fYtlqpqjs",
        "https://youtube.com/watch?list=example&v=e_fYtlqpqjs&t=30",
        "http://m.youtube.com/watch?v=e_fYtlqpqjs#t=30",
        "https://music.youtube.com/watch?v=e_fYtlqpqjs",
        "youtube.com/watch?v=e_fYtlqpqjs",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=e_fYtlqpqjs",
        "https://youtu.be/e_fYtlqpqjs?si=example&t=30",
        "youtu.be/e_fYtlqpqjs",
        "https://www.youtu.be/e_fYtlqpqjs/",
        "https://youtube.com/shorts/e_fYtlqpqjs?feature=share",
        "https://youtube.com/embed/e_fYtlqpqjs",
        "https://youtube.com/live/e_fYtlqpqjs",
    ],
)
def test_extracts_id_without_changing_case(value):
    assert parse_video_id(value) == (
        "AbC_12-xyZ9" if value == "AbC_12-xyZ9" else "e_fYtlqpqjs"
    )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "short",
        "e_fYtlqpqjsX",
        "e_fYtlqpqj!",
        "https://example.com/watch?v=e_fYtlqpqjs",
        "https://youtube.com.example.com/watch?v=e_fYtlqpqjs",
        "https://youtube.com@example.com/watch?v=e_fYtlqpqjs",
        "https://example.com@youtube.com/watch?v=e_fYtlqpqjs",
        "ftp://youtube.com/watch?v=e_fYtlqpqjs",
        "https://youtube.com/playlist?list=example",
        "https://youtube.com/@channel",
        "https://youtube.com/watch",
        "https://youtube.com/watch?v=",
        "https://youtube.com/watch?v=e_fYtlqpqjs&v=AbC_12-xyZ9",
        "https://youtu.be/",
        "https://youtu.be/e_fYtlqpqjs/extra",
        "https://youtube.com/shorts/e_fYtlqpqjs/extra",
        "https://youtube.com/redirect?q=https://youtu.be/e_fYtlqpqjs",
        "https://youtube.com/watch?v=e_fYtlqpqjs%00",
        "https://youtu.be/e_fYtl\nqpqjs",
        "https://youtu.be/e_fYtl\tqpqjs",
        "https://[bad/watch?v=e_fYtlqpqjs",
        "e_fYtlqpqjs AbC_12-xyZ9",
    ],
)
def test_rejects_invalid_or_ambiguous_input(value):
    with pytest.raises(InvalidRequestError):
        parse_video_id(value)


def test_invalid_link_error_does_not_echo_query_parameters():
    value = "https://example.com/watch?v=e_fYtlqpqjs&key=secret-key"
    with pytest.raises(InvalidRequestError) as caught:
        parse_video_id(value)
    assert "secret-key" not in "".join(traceback.format_exception(caught.value))


def test_video_list_keeps_first_occurrence_and_handles_lines():
    assert parse_video_ids(
        "AbC_12-xyZ9 https://youtu.be/e_fYtlqpqjs\nhttps://youtube.com/watch?v=AbC_12-xyZ9"
    ) == ("AbC_12-xyZ9", "e_fYtlqpqjs")


@pytest.mark.parametrize("value", ["", "   ", "e_fYtlqpqjs invalid"])
def test_video_list_rejects_invalid_input(value):
    with pytest.raises(InvalidRequestError):
        parse_video_ids(value)
