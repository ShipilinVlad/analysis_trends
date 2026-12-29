from datetime import UTC, datetime

import pytest

from youtube_analytics.errors import SettingsError
from youtube_analytics.models import CollectionSettings
from youtube_analytics.settings import parse_limit, parse_period


@pytest.mark.parametrize(
    ("value", "current", "expected"),
    [
        ("1", 10, 1),
        (" 25 ", 10, 25),
        ("all", 10, None),
        (" ALL ", 10, None),
        ("", 10, 10),
        ("   ", None, None),
        ("15", None, 15),
    ],
)
def test_parse_limit(value: str, current: int | None, expected: int | None) -> None:
    assert parse_limit(value, current) == expected


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "ten", "false"])
def test_rejects_invalid_limit_input(value: str) -> None:
    with pytest.raises(SettingsError, match="положительное целое"):
        parse_limit(value, 10)


def test_single_day_period_includes_entire_utc_day() -> None:
    start, end = parse_period("2026-11-11", "2026-11-11", None, None)

    assert start == datetime(2026, 11, 11, tzinfo=UTC)
    assert end == datetime(2026, 11, 12, tzinfo=UTC)
    settings = CollectionSettings(video_published_from=start, video_published_to=end)
    assert settings.video_published_to == end


@pytest.mark.parametrize(
    ("start", "end", "expected_end"),
    [
        ("2024-02-29", "2024-02-29", datetime(2024, 3, 1, tzinfo=UTC)),
        ("2026-12-31", "2026-12-31", datetime(2027, 1, 1, tzinfo=UTC)),
    ],
)
def test_end_date_handles_month_and_year_boundaries(
    start: str, end: str, expected_end: datetime
) -> None:
    assert parse_period(start, end, None, None)[1] == expected_end


def test_blank_period_input_preserves_existing_bounds() -> None:
    start = datetime(2026, 11, 11, tzinfo=UTC)
    end = datetime(2026, 11, 12, tzinfo=UTC)

    assert parse_period("", "  ", start, end) == (start, end)


def test_period_can_be_cleared_or_left_open() -> None:
    start = datetime(2026, 11, 11, tzinfo=UTC)
    end = datetime(2026, 11, 12, tzinfo=UTC)

    assert parse_period("all", " ALL ", start, end) == (None, None)
    assert parse_period("all", "", start, end) == (None, end)
    assert parse_period("", "all", start, end) == (start, None)


@pytest.mark.parametrize(
    "value",
    [
        "2026-02-29",
        "2026-13-01",
        "2026-11-31",
        "11.11.2026",
        "20261111",
        "2026-W46-3",
        "2026-1-1",
        "2026-11-11T00:00:00Z",
    ],
)
@pytest.mark.parametrize("bound", ["start", "end"])
def test_rejects_invalid_date_input(value: str, bound: str) -> None:
    with pytest.raises(SettingsError):
        parse_period(
            value if bound == "start" else "",
            value if bound == "end" else "",
            None,
            None,
        )


def test_rejects_reversed_period() -> None:
    with pytest.raises(SettingsError, match="Начальная дата"):
        parse_period("2026-11-12", "2026-11-11", None, None)


def test_rejects_period_conflicting_with_preserved_bound() -> None:
    with pytest.raises(SettingsError, match="Начальная дата"):
        parse_period("2026-11-12", "", None, datetime(2026, 11, 12, tzinfo=UTC))


def test_rejects_end_date_overflow() -> None:
    with pytest.raises(SettingsError, match="диапазон"):
        parse_period("", "9999-12-31", None, None)
