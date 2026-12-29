from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Generic, Protocol, TypeVar

from youtube_analytics.comment_pages import (
    CommentPage,
    CommentPageReader,
    PageComment,
    PageReadError,
    collect_comment_pages,
)
from youtube_analytics.errors import (
    ApiError,
    CommentUnavailableError,
    InvalidRequestError,
    QuotaExceededError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentCollectionResult,
    CommentRecord,
    CommentThread,
    ErrorRecord,
    InvalidRecord,
    ItemCounts,
    Operation,
    OperationReport,
    Page,
    StopReason,
)

# Match the syntax of the shared page contract for Python 3.11 parsers.
_CommentT = TypeVar("_CommentT", bound=CommentRecord | CommentThread)


class CommentThreadsClient(Protocol):
    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]: ...


class RepliesClient(Protocol):
    def fetch_replies(
        self, video_id: str, parent_id: str, page_token: str | None = None
    ) -> Page[CommentRecord]: ...


@dataclass(frozen=True)
class _YouTubeCommentPages(Generic[_CommentT]):  # noqa: UP046
    read: Callable[[str | None], Page[_CommentT]]

    def fetch_page(
        self, continuation: str | None, /
    ) -> CommentPage[_CommentT, InvalidRecord]:
        try:
            page = self.read(continuation)
        except ApiError as error:
            if isinstance(error, QuotaExceededError):
                stop_reason = StopReason.QUOTA_EXCEEDED
            elif isinstance(error, (VideoUnavailableError, CommentUnavailableError)):
                stop_reason = (
                    StopReason.DISABLED
                    if error.reason == "commentsDisabled"
                    else StopReason.UNAVAILABLE
                )
            else:
                stop_reason = StopReason.ERROR
            raise PageReadError(
                str(error),
                stop_reason=stop_reason,
                code=error.code,
                reason=error.reason,
            ) from error

        items = []
        for item in page.items:
            comment = item.comment if isinstance(item, CommentThread) else item
            items.append(PageComment(comment.comment_id, comment.published_at, item))
        return CommentPage(tuple(items), page.invalid_records, page.next_page_token)


def collect_top_level_comments(
    client: CommentThreadsClient,
    video_id: str,
    settings: CollectionSettings,
    on_page: Callable[[tuple[CommentThread, ...]], None],
    on_invalid: Callable[[tuple[InvalidRecord, ...]], None] | None = None,
    on_progress: Callable[[ItemCounts], StopReason | None] | None = None,
    *,
    seen_ids: set[str] | None = None,
) -> CommentCollectionResult:
    video_id = video_id.strip()
    if not video_id:
        raise InvalidRequestError("Нужен ID видео")
    return _collect_youtube_pages(
        _YouTubeCommentPages(partial(client.fetch_comment_threads, video_id)),
        OperationReport(operation=Operation.TOP_LEVEL_COMMENTS, video_id=video_id),
        settings,
        settings.max_top_level_comments_per_video,
        on_page,
        on_invalid,
        on_progress,
        seen_ids,
    )


def collect_replies(
    client: RepliesClient,
    video_id: str,
    parent_id: str,
    settings: CollectionSettings,
    on_page: Callable[[tuple[CommentRecord, ...]], None],
    on_invalid: Callable[[tuple[InvalidRecord, ...]], None] | None = None,
    on_progress: Callable[[ItemCounts], StopReason | None] | None = None,
    *,
    seen_ids: set[str] | None = None,
) -> CommentCollectionResult:
    video_id = video_id.strip()
    parent_id = parent_id.strip()
    if not video_id or not parent_id:
        raise InvalidRequestError("Нужны ID видео и родителя")
    scope = OperationReport(
        operation=Operation.REPLIES, video_id=video_id, parent_id=parent_id
    )
    if not settings.include_replies:
        return CommentCollectionResult(
            operation=scope.model_copy(update={"stop_reason": StopReason.SKIPPED})
        )
    return _collect_youtube_pages(
        _YouTubeCommentPages(partial(client.fetch_replies, video_id, parent_id)),
        scope,
        settings,
        settings.max_replies_per_thread,
        on_page,
        on_invalid,
        on_progress,
        seen_ids,
    )


def _collect_youtube_pages(  # noqa: UP047
    reader: CommentPageReader[_CommentT, InvalidRecord],
    scope: OperationReport,
    settings: CollectionSettings,
    limit: int | None,
    on_page: Callable[[tuple[_CommentT, ...]], None],
    on_invalid: Callable[[tuple[InvalidRecord, ...]], None] | None,
    on_progress: Callable[[ItemCounts], StopReason | None] | None,
    seen_ids: set[str] | None,
) -> CommentCollectionResult:
    report_invalid: Callable[[tuple[InvalidRecord, ...], int], None] | None = None
    if on_invalid is not None:

        def attach_page_index(
            records: tuple[InvalidRecord, ...], page_index: int
        ) -> None:
            on_invalid(
                tuple(
                    record.model_copy(update={"page_index": page_index})
                    for record in records
                )
            )

        report_invalid = attach_page_index

    scan = collect_comment_pages(
        reader,
        on_page,
        limit=limit,
        published_from=settings.comment_published_from,
        published_to=settings.comment_published_to,
        on_invalid=report_invalid,
        on_progress=on_progress,
        seen_ids=seen_ids,
    )
    errors = ()
    if scan.error is not None:
        errors = (
            ErrorRecord(
                operation=scope.operation,
                video_id=scope.video_id,
                parent_id=scope.parent_id,
                code=scan.error.code,
                reason=scan.error.reason or "apiError",
            ),
        )
    return CommentCollectionResult(
        operation=scope.model_copy(
            update={
                "stop_reason": scan.stop_reason,
                "collected": scan.item_counts.saved_comments,
            }
        ),
        requests=scan.requests,
        errors=errors,
        item_counts=scan.item_counts,
    )
