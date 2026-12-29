from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from re import fullmatch
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from youtube_analytics.analysis.adapters import (
    SentimentAnalyzer,
    sentiment_analyzers,
)
from youtube_analytics.analysis.finetune import latest_finetuned
from youtube_analytics.analysis.pipeline import SentimentProgress, analyze_sentiment
from youtube_analytics.analysis.selection import default_model, ordered_models
from youtube_analytics.analysis.vector_sentiment import latest_model
from youtube_analytics.api.auth import current_user
from youtube_analytics.api.jobs import (
    Job,
    JobConflictError,
    JobContext,
    JobKind,
    JobManager,
)
from youtube_analytics.api.runs import run_directory
from youtube_analytics.api.users import UserAccount
from youtube_analytics.api.vk import VkPostRequest, vk_collection_work
from youtube_analytics.errors import InvalidRequestError
from youtube_analytics.group_runner import run_video_group
from youtube_analytics.models import CollectionSettings, RunReport, SearchQuery
from youtube_analytics.preprocessing import (
    PreprocessingProgress,
    PreprocessingReport,
    PreprocessingSettings,
    process_export,
)
from youtube_analytics.runner import run_video_collection
from youtube_analytics.search_runner import run_search_collection
from youtube_analytics.settings import (
    EnvironmentSettings,
    load_settings,
    resolve_output_dir,
)
from youtube_analytics.video_input import parse_video_ids
from youtube_analytics.youtube_client import YouTubeClient

router = APIRouter(prefix="/jobs", tags=["jobs"])
ClientFactory = Callable[[Any], AbstractContextManager[Any]]
MAX_VIDEOS = 50


class CollectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["search", "videos"]
    ru: str | None = Field(default=None, max_length=200)
    en: str | None = Field(default=None, max_length=200)
    de: str | None = Field(default=None, max_length=200)
    videos: str | None = Field(default=None, max_length=10000)
    preprocess: bool = True
    sentiment: bool = True

    @model_validator(mode="after")
    def validate_mode(self) -> "CollectRequest":
        if self.mode == "search":
            if not (self.ru or "").strip() or not (self.en or "").strip():
                raise ValueError("Нужны русский и английский поисковые запросы")
            if self.videos:
                raise ValueError("Для поиска список видео не нужен")
        elif not (self.videos or "").strip():
            raise ValueError("Нужен список ссылок или ID видео")
        return self

    def queries(self) -> tuple[SearchQuery, ...]:
        return tuple(
            SearchQuery(query_id=language, language_hint=language, text=text.strip())
            for language, text in (("ru", self.ru), ("en", self.en), ("de", self.de))
            if text and text.strip()
        )


class PreprocessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str


class SentimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    processing_id: str | None = None
    model: str | None = None


def _model_marker(name: str) -> Path | None:
    if name == "xlmr-finetuned":
        return latest_finetuned()
    if name == "embeddings-logreg":
        return latest_model()
    return None


def _analyzer(request: Request, name: str) -> SentimentAnalyzer:
    cache: dict[tuple[str, Path | None], SentimentAnalyzer] = (
        request.app.state.analyzers
    )
    key = (name, _model_marker(name))
    if key not in cache:
        for old in [item for item in cache if item[0] == name]:
            cache.pop(old)
        cache[key] = request.app.state.analyzer_factory(name)
    return cache[key]


def _check_model(name: str | None) -> str:
    model = default_model() if name is None else name.strip().casefold()
    if model not in sentiment_analyzers():
        raise HTTPException(
            status_code=422,
            detail=f"Неизвестная модель. Доступны: {', '.join(ordered_models())}",
        )
    return model


def _latest_preprocessing(directory: Path) -> Path:
    for path in sorted(
        directory.glob("preprocessing/prep_*/preprocessing_report.json"), reverse=True
    ):
        try:
            PreprocessingReport.model_validate_json(path.read_text("utf-8"))
        except (OSError, UnicodeError, ValidationError):
            continue
        return path
    raise HTTPException(
        status_code=409,
        detail="Нет предобработки текущей версии, сначала запустите предобработку",
    )


def _analyze(
    request: Request, context: JobContext, report_path: Path, model: str
) -> None:
    context.report(phase="sentiment", records=0, total=0, model=model)
    analyzer = _analyzer(request, model)

    def show(progress: SentimentProgress) -> None:
        context.report(
            phase="sentiment", records=progress.records, total=progress.total
        )

    report = analyze_sentiment(report_path, analyzer=analyzer, on_progress=show)
    context.result(
        analysis_id=report.analysis_id,
        sentiment_status=report.status,
        model_id=report.model_id,
        analyzed_records=report.counters.analyzed_records,
    )


def _jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def _start(
    request: Request,
    account: UserAccount,
    kind: JobKind,
    description: str,
    work: Callable[[JobContext], None],
) -> Job:
    try:
        return _jobs(request).start(kind, description, account.username, work)
    except JobConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from None


def _collection_progress(context: JobContext) -> Callable[[RunReport], None]:
    def show(report: RunReport) -> None:
        counters = report.counters
        context.report(
            run_id=report.run_id,
            videos_found=counters.videos_found,
            videos_processed=counters.videos_processed,
            top_level_comments=counters.top_level_comments,
            replies=counters.replies,
            invalid_records=counters.item_counts.invalid_records,
        )

    return show


def _preprocess(
    context: JobContext, report_path: Path, settings: CollectionSettings
) -> PreprocessingReport:
    def show(progress: PreprocessingProgress) -> None:
        context.report(
            phase=progress.phase,
            records=progress.records,
            total=progress.total,
        )

    report = process_export(
        report_path,
        settings=PreprocessingSettings.from_collection(settings),
        on_progress=show,
    )
    context.result(
        processing_id=report.processing_id,
        preprocessing_status=report.status,
        output_records=report.counters.output_records,
        sentiment_included=report.counters.sentiment_included,
    )
    return report


@router.post("/collect/vk", status_code=202)
def start_vk_collection(
    payload: VkPostRequest,
    request: Request,
    account: Annotated[UserAccount, Depends(current_user)],
) -> Job:
    return _start(
        request,
        account,
        "collect_vk",
        f"VK wall{payload.owner_id}_{payload.post_id}",
        vk_collection_work(payload),
    )


@router.post("/collect", status_code=202)
def start_collection(
    payload: CollectRequest,
    request: Request,
    account: Annotated[UserAccount, Depends(current_user)],
) -> Job:
    try:
        key = EnvironmentSettings().youtube_api_key
    except ValidationError:
        key = None
    if key is None or not key.get_secret_value().strip():
        raise HTTPException(
            status_code=409, detail="На сервере не задан YOUTUBE_API_KEY"
        )
    settings = load_settings(request.app.state.settings_path)
    video_ids: tuple[str, ...] = ()
    if payload.mode == "videos":
        try:
            video_ids = tuple(dict.fromkeys(parse_video_ids(payload.videos or "")))
        except InvalidRequestError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        if len(video_ids) > MAX_VIDEOS:
            raise HTTPException(
                status_code=422, detail=f"Не больше {MAX_VIDEOS} видео за один сбор"
            )
    queries = payload.queries()
    model = _check_model(None) if payload.preprocess and payload.sentiment else None
    factory: ClientFactory = request.app.state.youtube_client_factory

    def work(context: JobContext) -> None:
        progress = _collection_progress(context)
        with factory(key) as client:
            if payload.mode == "search":
                report = run_search_collection(
                    client, queries, settings, on_progress=progress
                )
            elif len(video_ids) == 1:
                report = run_video_collection(
                    client, video_ids[0], settings, on_progress=progress
                )
            else:
                report = run_video_group(
                    client, video_ids, settings, on_progress=progress
                )
        context.result(run_id=report.run_id, run_status=report.status)
        if payload.preprocess and not context.cancelled:
            directory = resolve_output_dir(settings.output_dir) / report.run_id
            prepared = _preprocess(context, directory / "report.json", settings)
            if model is not None and not context.cancelled:
                _analyze(request, context, prepared.files["report"], model)

    if payload.mode == "search":
        description = "Сбор по запросам: " + ", ".join(q.text for q in queries)
    else:
        description = f"Сбор по видео: {len(video_ids)}"
    return _start(request, account, "collect", description, work)


@router.post("/preprocess", status_code=202)
def start_preprocessing(
    payload: PreprocessRequest,
    request: Request,
    account: Annotated[UserAccount, Depends(current_user)],
) -> Job:
    directory = run_directory(request, payload.run_id)
    settings = load_settings(request.app.state.settings_path)

    def work(context: JobContext) -> None:
        context.result(run_id=payload.run_id)
        _preprocess(context, directory / "report.json", settings)

    return _start(
        request, account, "preprocess", f"Предобработка {payload.run_id}", work
    )


@router.post("/sentiment", status_code=202)
def start_sentiment(
    payload: SentimentRequest,
    request: Request,
    account: Annotated[UserAccount, Depends(current_user)],
) -> Job:
    directory = run_directory(request, payload.run_id)
    model = _check_model(payload.model)
    if payload.processing_id is None:
        report_path = _latest_preprocessing(directory)
    else:
        if (
            fullmatch(r"prep_[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}", payload.processing_id)
            is None
        ):
            raise HTTPException(status_code=404, detail="Предобработка не найдена")
        report_path = (
            directory
            / "preprocessing"
            / payload.processing_id
            / "preprocessing_report.json"
        )
        if not report_path.is_file():
            raise HTTPException(status_code=404, detail="Предобработка не найдена")

    def work(context: JobContext) -> None:
        context.result(run_id=payload.run_id, processing_id=report_path.parent.name)
        _analyze(request, context, report_path, model)

    return _start(
        request,
        account,
        "sentiment",
        f"Тональность {payload.run_id} ({model})",
        work,
    )


@router.get("")
def list_jobs(request: Request) -> list[Job]:
    return _jobs(request).list()


@router.get("/{job_id}")
def read_job(job_id: str, request: Request) -> Job:
    job = _jobs(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return job


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> Job:
    job = _jobs(request).cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return job


def default_client_factory(key: Any) -> AbstractContextManager[Any]:
    return YouTubeClient(key)
