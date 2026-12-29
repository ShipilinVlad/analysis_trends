from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from youtube_analytics.models import CollectionSettings


def test_default_settings() -> None:
    settings = CollectionSettings()

    assert settings.schema_version == 1
    assert settings.max_videos_per_language == 10
    assert settings.max_top_level_comments_per_video == 500
    assert settings.max_replies_per_thread == 100
    assert settings.include_replies is True
    assert settings.video_order == "relevance"
    assert settings.export_format == "json"
    assert settings.output_dir == Path("data/exports")
    assert settings.video_published_from is None
    assert settings.video_published_to is None
    assert settings.comment_published_from is None
    assert settings.comment_published_to is None


@pytest.mark.parametrize(
    "field",
    [
        "max_videos_per_language",
        "max_top_level_comments_per_video",
        "max_replies_per_thread",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "10", "all"])
def test_rejects_invalid_limits(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        CollectionSettings.model_validate({field: value})


def test_accepts_unlimited_collection_with_replies_disabled() -> None:
    settings = CollectionSettings(
        max_videos_per_language=None,
        max_top_level_comments_per_video=None,
        max_replies_per_thread=None,
        include_replies=False,
    )

    restored = CollectionSettings.model_validate_json(settings.model_dump_json())

    assert restored == settings
    assert restored.max_videos_per_language is None
    assert restored.include_replies is False


@pytest.mark.parametrize(
    "values",
    [
        {"video_order": "rating"},
        {"export_format": "xlsx"},
        {"schema_version": 2},
        {"schema_version": True},
        {"include_replies": "false"},
        {"output_dir": ""},
        {"output_dir": "   "},
        {"youtube_api_key": "test-key"},
    ],
)
def test_rejects_invalid_settings(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CollectionSettings.model_validate(values)


@pytest.mark.parametrize("period", ["video", "comment"])
@pytest.mark.parametrize("end_day", [10, 11])
def test_rejects_empty_or_reversed_period(period: str, end_day: int) -> None:
    with pytest.raises(ValidationError):
        CollectionSettings.model_validate(
            {
                f"{period}_published_from": datetime(2026, 11, 11, tzinfo=UTC),
                f"{period}_published_to": datetime(2026, 11, end_day, tzinfo=UTC),
            }
        )


@pytest.mark.parametrize("period", ["video", "comment"])
def test_normalizes_dates_and_preserves_them_in_json(period: str) -> None:
    start = datetime(2026, 11, 11, 7, tzinfo=timezone(timedelta(hours=7)))
    settings = CollectionSettings.model_validate(
        {
            f"{period}_published_from": start,
            f"{period}_published_to": start + timedelta(days=1),
            "output_dir": "data/exports/проверка",
        }
    )

    restored = CollectionSettings.model_validate_json(settings.model_dump_json())

    assert getattr(restored, f"{period}_published_from") == datetime(
        2026, 11, 11, tzinfo=UTC
    )
    assert getattr(restored, f"{period}_published_from").tzinfo == UTC
    assert restored == settings


def test_rejects_naive_datetime() -> None:
    with pytest.raises(ValidationError):
        CollectionSettings(video_published_from=datetime(2026, 11, 11))


def test_settings_cannot_be_modified_in_place() -> None:
    settings = CollectionSettings()

    with pytest.raises(ValidationError):
        settings.include_replies = False

    assert settings.include_replies is True
