from datetime import UTC, datetime
from pathlib import Path
from re import fullmatch
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, TypeAdapter, ValidationError

from youtube_analytics.analysis.models import SentimentReport
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    DATA_RETENTION_PERIOD,
    CommentRecord,
    RunReport,
    RunStatus,
    SearchQuery,
    VideoRecord,
)
from youtube_analytics.preprocessing.models import PreprocessingReport
from youtube_analytics.retention import scan_retention
from youtube_analytics.settings import load_settings, resolve_output_dir
from youtube_analytics.storage import iter_comments

router = APIRouter(prefix="/runs", tags=["runs"])
VIDEOS = TypeAdapter(list[VideoRecord])
MAX_PAGE = 200


class SentimentSummary(BaseModel):
    analysis_id: str
    current: bool
    model_id: str | None = None
    status: RunStatus | None = None
    started_at: datetime | None = None
    analyzed_records: int | None = None
    label_counts: dict[str, dict[str, int]] | None = None


class PreprocessingSummary(BaseModel):
    processing_id: str
    current: bool
    status: RunStatus | None = None
    started_at: datetime | None = None
    output_records: int | None = None
    sentiment_included: int | None = None
    language_counts: dict[str, int] | None = None
    analyses: list[SentimentSummary] = []


class RunSummary(BaseModel):
    run_id: str
    status: RunStatus
    started_at: datetime
    finished_at: datetime | None
    queries: tuple[SearchQuery, ...]
    requested_videos: int
    videos_processed: int
    top_level_comments: int
    replies: int
    review_due_at: datetime
    expired: bool


class RunIssue(BaseModel):
    run_id: str
    message: str


class RunList(BaseModel):
    runs: list[RunSummary]
    issues: list[RunIssue]


class RunDetail(BaseModel):
    summary: RunSummary
    report: RunReport
    videos: list[VideoRecord]
    preprocessing: list[PreprocessingSummary]


class CommentPage(BaseModel):
    total: int
    offset: int
    limit: int
    comments: list[CommentRecord]


def _output_dir(request: Request) -> Path:
    return resolve_output_dir(load_settings(request.app.state.settings_path).output_dir)


def _summary(report: RunReport, now: datetime) -> RunSummary:
    due = (
        report.retention.review_due_at
        if report.retention is not None
        else report.started_at + DATA_RETENTION_PERIOD
    )
    return RunSummary(
        run_id=report.run_id,
        status=report.status,
        started_at=report.started_at,
        finished_at=report.finished_at,
        queries=report.queries,
        requested_videos=len(report.requested_video_ids),
        videos_processed=report.counters.videos_processed,
        top_level_comments=report.counters.top_level_comments,
        replies=report.counters.replies,
        review_due_at=due,
        expired=now >= due,
    )


def run_directory(request: Request, run_id: str) -> Path:
    if fullmatch(r"[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}", run_id) is None:
        raise HTTPException(status_code=404, detail="Запуск не найден")
    directory = _output_dir(request) / run_id
    if directory.is_symlink() or not (directory / "report.json").is_file():
        raise HTTPException(status_code=404, detail="Запуск не найден")
    return directory


def _read_report(directory: Path) -> RunReport:
    try:
        report = RunReport.model_validate_json(
            (directory / "report.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError):
        raise StorageError("Некорректный отчёт запуска") from None
    if report.run_id != directory.name:
        raise StorageError("ID отчёта не совпадает с именем папки запуска")
    return report


def _sentiment(directory: Path) -> list[SentimentSummary]:
    result = []
    for path in sorted(directory.glob("sentiment/sent_*/sentiment_report.json")):
        try:
            report = SentimentReport.model_validate_json(path.read_text("utf-8"))
        except (OSError, UnicodeError, ValidationError):
            result.append(SentimentSummary(analysis_id=path.parent.name, current=False))
            continue
        result.append(
            SentimentSummary(
                analysis_id=report.analysis_id,
                current=True,
                model_id=report.model_id,
                status=report.status,
                started_at=report.started_at,
                analyzed_records=report.counters.analyzed_records,
                label_counts={
                    language: dict(counts)
                    for language, counts in report.counters.label_counts.items()
                },
            )
        )
    return result


def _preprocessing(directory: Path) -> list[PreprocessingSummary]:
    result = []
    for path in sorted(
        directory.glob("preprocessing/prep_*/preprocessing_report.json")
    ):
        try:
            report = PreprocessingReport.model_validate_json(path.read_text("utf-8"))
        except (OSError, UnicodeError, ValidationError):
            result.append(
                PreprocessingSummary(processing_id=path.parent.name, current=False)
            )
            continue
        result.append(
            PreprocessingSummary(
                processing_id=report.processing_id,
                current=True,
                status=report.status,
                started_at=report.started_at,
                output_records=report.counters.output_records,
                sentiment_included=report.counters.sentiment_included,
                language_counts=dict(report.counters.language_counts),
                analyses=_sentiment(path.parent),
            )
        )
    return result


@router.get("")
def list_runs(request: Request) -> RunList:
    now = datetime.now(UTC)
    scan = scan_retention(_output_dir(request), now=now)
    runs = []
    issues = [
        RunIssue(run_id=issue.directory.name, message=issue.message)
        for issue in scan.issues
    ]
    for stored in scan.runs:
        try:
            runs.append(_summary(_read_report(stored.directory), now))
        except StorageError as error:
            issues.append(RunIssue(run_id=stored.run_id, message=str(error)))
    runs.sort(key=lambda run: run.started_at, reverse=True)
    return RunList(runs=runs, issues=issues)


@router.get("/{run_id}")
def read_run(run_id: str, request: Request) -> RunDetail:
    directory = run_directory(request, run_id)
    report = _read_report(directory)
    videos: list[VideoRecord] = []
    videos_path = directory / "videos.json"
    if videos_path.is_file():
        try:
            videos = VIDEOS.validate_json(videos_path.read_bytes())
        except (OSError, ValidationError):
            raise StorageError("Некорректный файл videos.json") from None
    return RunDetail(
        summary=_summary(report, datetime.now(UTC)),
        report=report,
        videos=videos,
        preprocessing=_preprocessing(directory),
    )


@router.get("/{run_id}/comments")
def read_comments(
    run_id: str,
    request: Request,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    video_id: Annotated[str | None, Query(max_length=64)] = None,
    search: Annotated[str | None, Query(max_length=200)] = None,
    replies: Annotated[bool | None, Query()] = None,
) -> CommentPage:
    directory = run_directory(request, run_id)
    journal = directory / "comments.jsonl"
    if not journal.is_file():
        raise HTTPException(status_code=404, detail="В запуске нет комментариев")
    needle = None if not search else search.casefold()
    total = 0
    page: list[CommentRecord] = []
    for comment in iter_comments(journal):
        if video_id is not None and comment.video_id != video_id:
            continue
        if replies is not None and (comment.parent_id is not None) != replies:
            continue
        if needle is not None and needle not in comment.text.casefold():
            continue
        if offset <= total < offset + limit:
            page.append(comment)
        total += 1
    return CommentPage(total=total, offset=offset, limit=limit, comments=page)
