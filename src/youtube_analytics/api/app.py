import os
from importlib import metadata
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from youtube_analytics.analysis.adapters import create_sentiment_analyzer
from youtube_analytics.api.auth import (
    SECRET_PATH,
    LoginLimiter,
    SessionManager,
    current_user,
    load_secret,
    same_origin,
)
from youtube_analytics.api.auth import router as auth_router
from youtube_analytics.api.jobs import JobManager
from youtube_analytics.api.runs import router as runs_router
from youtube_analytics.api.sentiment import router as sentiment_router
from youtube_analytics.api.settings import router as settings_router
from youtube_analytics.api.tasks import default_client_factory
from youtube_analytics.api.tasks import router as tasks_router
from youtube_analytics.api.users import USERS_PATH, UserStore
from youtube_analytics.api.vk import check_vk_storage
from youtube_analytics.api.vk import router as vk_router
from youtube_analytics.errors import SettingsError, StorageError
from youtube_analytics.settings import SETTINGS_PATH


def _version() -> str:
    try:
        return metadata.version("youtube-analytics")
    except metadata.PackageNotFoundError:
        return "unknown"


def _secure_cookies() -> bool:
    return os.environ.get("YOUTUBE_ANALYTICS_COOKIE_SECURE", "1").strip() not in (
        "0",
        "false",
        "no",
    )


def create_app(
    settings_path: Path = SETTINGS_PATH,
    *,
    users_path: Path = USERS_PATH,
    secret_path: Path = SECRET_PATH,
    secure_cookies: bool | None = None,
) -> FastAPI:
    check_vk_storage()
    app = FastAPI(
        title="YouTube Analytics",
        version=_version(),
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings_path = settings_path
    app.state.sessions = SessionManager(load_secret(secret_path), UserStore(users_path))
    app.state.login_limiter = LoginLimiter()
    app.state.jobs = JobManager()
    app.state.youtube_client_factory = default_client_factory
    app.state.analyzer_factory = create_sentiment_analyzer
    app.state.analyzers = {}
    app.state.secure_cookies = (
        _secure_cookies() if secure_cookies is None else secure_cookies
    )

    @app.exception_handler(SettingsError)
    async def settings_error(request: Request, error: SettingsError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(error)})

    @app.exception_handler(StorageError)
    async def storage_error(request: Request, error: StorageError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(error)})

    @app.get("/api/health", tags=["service"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": app.version}

    protected = [Depends(current_user), Depends(same_origin)]
    app.include_router(auth_router, prefix="/api")
    app.include_router(settings_router, prefix="/api", dependencies=protected)
    app.include_router(runs_router, prefix="/api", dependencies=protected)
    app.include_router(sentiment_router, prefix="/api", dependencies=protected)
    app.include_router(tasks_router, prefix="/api", dependencies=protected)
    app.include_router(vk_router, prefix="/api", dependencies=protected)
    return app
