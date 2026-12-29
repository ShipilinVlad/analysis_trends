from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from youtube_analytics.analysis.selection import default_model, ordered_models
from youtube_analytics.models import CollectionSettings, Limit, PublicNames
from youtube_analytics.settings import EnvironmentSettings, load_settings, save_settings

router = APIRouter(tags=["settings"])


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_videos_per_language: Limit
    max_top_level_comments_per_video: Limit
    include_replies: bool
    max_replies_per_thread: Limit
    video_order: Literal["relevance", "date", "viewCount"]
    video_published_from: datetime | None = None
    video_published_to: datetime | None = None
    comment_published_from: datetime | None = None
    comment_published_to: datetime | None = None
    export_format: Literal["json", "csv"]


class PublicNamesUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: PublicNames
    frequent_names_min_comments: int | None = None
    frequent_names_min_videos: int | None = None


class SettingsView(BaseModel):
    settings: CollectionSettings
    api_key_configured: bool
    sentiment_models: tuple[str, ...]
    default_sentiment_model: str


def _settings_path(request: Request) -> Path:
    return request.app.state.settings_path


def _view(settings: CollectionSettings) -> SettingsView:
    return SettingsView(
        settings=settings,
        api_key_configured=EnvironmentSettings().youtube_api_key is not None,
        sentiment_models=ordered_models(),
        default_sentiment_model=default_model(),
    )


@router.get("/settings")
def read_settings(request: Request) -> SettingsView:
    return _view(load_settings(_settings_path(request)))


@router.put("/settings")
def update_settings(update: SettingsUpdate, request: Request) -> SettingsView:
    path = _settings_path(request)
    current = load_settings(path)
    try:
        settings = CollectionSettings.model_validate(
            current.model_dump() | update.model_dump()
        )
    except ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail="; ".join(item["msg"] for item in error.errors(include_url=False)),
        ) from None
    save_settings(settings, path)
    return _view(settings)


@router.put("/settings/public-names")
def update_public_names(update: PublicNamesUpdate, request: Request) -> SettingsView:
    path = _settings_path(request)
    current = load_settings(path)
    changes = update.model_dump(exclude_none=True)
    changes["public_names"] = changes.pop("names")
    try:
        settings = CollectionSettings.model_validate(current.model_dump() | changes)
    except ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail="; ".join(item["msg"] for item in error.errors(include_url=False)),
        ) from None
    save_settings(settings, path)
    return _view(settings)
