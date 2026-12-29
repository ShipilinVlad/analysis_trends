from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from re import fullmatch
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ValidationError

from youtube_analytics.analysis.adapters import SENTIMENT_LABELS, SentimentLabel
from youtube_analytics.analysis.models import (
    CommentScope,
    SentimentRecord,
    SentimentReport,
    language_group,
)
from youtube_analytics.api.runs import MAX_PAGE, VIDEOS, run_directory
from youtube_analytics.errors import StorageError
from youtube_analytics.preprocessing.models import PreparedComment

router = APIRouter(prefix="/runs", tags=["sentiment"])
Period = Literal["day", "week", "month"]


class LabelCounts(BaseModel):
    negative: int = 0
    neutral: int = 0
    positive: int = 0
    total: int = 0
    index: float | None = None


class VideoSentiment(BaseModel):
    video_id: str
    title: str | None
    counts: LabelCounts


class TimelinePoint(BaseModel):
    period_start: str
    language: str
    counts: LabelCounts


class SentimentOverview(BaseModel):
    report: SentimentReport
    overall: LabelCounts
    by_language: dict[str, LabelCounts]
    by_scope: dict[CommentScope, LabelCounts]
    by_video: list[VideoSentiment]
    period: Period
    timeline: list[TimelinePoint]


class LabeledComment(BaseModel):
    comment_id: str
    video_id: str
    parent_id: str | None
    published_at: datetime | None
    language: str | None
    scope: CommentScope
    label: SentimentLabel
    confidence: float
    text: str | None


class LabeledCommentPage(BaseModel):
    total: int
    offset: int
    limit: int
    comments: list[LabeledComment]


def counts(counter: Counter[str]) -> LabelCounts:
    total = sum(counter[label] for label in SENTIMENT_LABELS)
    return LabelCounts(
        **{label: counter[label] for label in SENTIMENT_LABELS},
        total=total,
        index=round((counter["positive"] - counter["negative"]) / total, 4)
        if total
        else None,
    )


def period_start(moment: datetime, period: Period) -> str:
    day = moment.date()
    if period == "week":
        day -= timedelta(days=day.weekday())
    elif period == "month":
        day = day.replace(day=1)
    return day.isoformat()


def analysis_directory(request: Request, run_id: str, analysis_id: str) -> Path:
    directory = run_directory(request, run_id)
    if fullmatch(r"sent_[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}", analysis_id) is None:
        raise HTTPException(status_code=404, detail="Анализ не найден")
    found = [
        path
        for path in directory.glob(f"preprocessing/prep_*/sentiment/{analysis_id}")
        if not path.is_symlink() and (path / "sentiment_report.json").is_file()
    ]
    if len(found) != 1:
        raise HTTPException(status_code=404, detail="Анализ не найден")
    return found[0]


def _report(directory: Path) -> SentimentReport:
    try:
        return SentimentReport.model_validate_json(
            (directory / "sentiment_report.json").read_text("utf-8")
        )
    except (OSError, UnicodeError, ValidationError):
        raise StorageError(
            "Отчёт тональности создан другой версией программы, повторите анализ"
        ) from None


def _records(directory: Path) -> Iterator[SentimentRecord]:
    try:
        with (directory / "sentiment.jsonl").open("rb") as journal:
            for number, line in enumerate(journal, start=1):
                try:
                    yield SentimentRecord.model_validate_json(line)
                except ValidationError:
                    raise StorageError(
                        f"Некорректная запись sentiment.jsonl. Строка: {number}"
                    ) from None
    except OSError:
        raise StorageError("Не удалось прочитать sentiment.jsonl") from None


def _texts(directory: Path, wanted: set[str]) -> dict[str, str | None]:
    journal = directory.parent.parent / "prepared_comments.jsonl"
    result: dict[str, str | None] = {}
    try:
        with journal.open("rb") as file:
            for line in file:
                try:
                    item = PreparedComment.model_validate_json(line)
                except ValidationError:
                    raise StorageError(
                        "Предобработка создана другой версией программы"
                    ) from None
                if item.comment_id in wanted:
                    result[item.comment_id] = item.masked_text
    except OSError:
        raise StorageError("Не удалось прочитать prepared_comments.jsonl") from None
    return result


@router.get("/{run_id}/sentiment/{analysis_id}")
def sentiment_overview(
    run_id: str,
    analysis_id: str,
    request: Request,
    period: Period = "day",
) -> SentimentOverview:
    directory = analysis_directory(request, run_id, analysis_id)
    report = _report(directory)
    overall: Counter[str] = Counter()
    languages: defaultdict[str, Counter[str]] = defaultdict(Counter)
    scopes: defaultdict[str, Counter[str]] = defaultdict(Counter)
    videos: defaultdict[str, Counter[str]] = defaultdict(Counter)
    timeline: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for record in _records(directory):
        language = language_group(record.language)
        overall[record.label] += 1
        languages[language][record.label] += 1
        scopes[record.scope][record.label] += 1
        videos[record.video_id][record.label] += 1
        if record.published_at is not None:
            key = (period_start(record.published_at, period), language)
            timeline[key][record.label] += 1
    titles: dict[str, str] = {}
    videos_path = run_directory(request, run_id) / "videos.json"
    if videos_path.is_file():
        try:
            titles = {
                video.video_id: video.title
                for video in VIDEOS.validate_json(videos_path.read_bytes())
            }
        except (OSError, ValidationError):
            titles = {}
    return SentimentOverview(
        report=report,
        overall=counts(overall),
        by_language={name: counts(value) for name, value in sorted(languages.items())},
        by_scope={name: counts(value) for name, value in sorted(scopes.items())},
        by_video=sorted(
            (
                VideoSentiment(
                    video_id=video_id, title=titles.get(video_id), counts=counts(value)
                )
                for video_id, value in videos.items()
            ),
            key=lambda item: item.counts.total,
            reverse=True,
        ),
        period=period,
        timeline=[
            TimelinePoint(period_start=start, language=language, counts=counts(value))
            for (start, language), value in sorted(timeline.items())
        ],
    )


@router.get("/{run_id}/sentiment/{analysis_id}/comments")
def sentiment_comments(
    run_id: str,
    analysis_id: str,
    request: Request,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    label: SentimentLabel | None = None,
    language: Annotated[str | None, Query(max_length=16)] = None,
    video_id: Annotated[str | None, Query(max_length=64)] = None,
    scope: CommentScope | None = None,
) -> LabeledCommentPage:
    directory = analysis_directory(request, run_id, analysis_id)
    total = 0
    page: list[SentimentRecord] = []
    for record in _records(directory):
        if label is not None and record.label != label:
            continue
        if language is not None and language_group(record.language) != language:
            continue
        if video_id is not None and record.video_id != video_id:
            continue
        if scope is not None and record.scope != scope:
            continue
        if offset <= total < offset + limit:
            page.append(record)
        total += 1
    texts = _texts(directory, {record.comment_id for record in page})
    return LabeledCommentPage(
        total=total,
        offset=offset,
        limit=limit,
        comments=[
            LabeledComment(
                comment_id=record.comment_id,
                video_id=record.video_id,
                parent_id=record.parent_id,
                published_at=record.published_at,
                language=record.language,
                scope=record.scope,
                label=record.label,
                confidence=getattr(record.scores, record.label),
                text=texts.get(record.comment_id),
            )
            for record in page
        ],
    )
