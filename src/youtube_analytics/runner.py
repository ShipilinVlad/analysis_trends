from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from youtube_analytics.collector import (
    CommentThreadsClient,
    RepliesClient,
    collect_replies,
    collect_top_level_comments,
)
from youtube_analytics.errors import ApiError, InvalidRequestError, StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    ErrorRecord,
    ItemCounts,
    Operation,
    OperationReport,
    Page,
    RequestCounts,
    RunCounters,
    RunReport,
    RunStatus,
    StopReason,
    VideoRecord,
)
from youtube_analytics.storage import RunStorage

MAX_VIDEO_IDS = 50


class VideoClient(CommentThreadsClient, RepliesClient, Protocol):
    pass


@dataclass
class _CountingClient:
    client: VideoClient
    parent_requests: int = 0
    reply_requests: int = 0
    _baseline: RequestCounts | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        counts = getattr(self.client, "request_counts", None)
        if isinstance(counts, RequestCounts):
            self._baseline = counts

    @property
    def counts(self) -> RequestCounts:
        current = getattr(self.client, "request_counts", None)
        if self._baseline is not None and isinstance(current, RequestCounts):
            return RequestCounts.model_validate(
                {
                    name: getattr(current, name) - getattr(self._baseline, name)
                    for name in RequestCounts.model_fields
                }
            )
        return RequestCounts(
            top_level_comments=self.parent_requests, replies=self.reply_requests
        )

    @property
    def request_counts(self) -> RequestCounts:
        return self.counts

    def fetch_comment_threads(
        self, video_id: str, page_token: str | None = None
    ) -> Page[CommentThread]:
        self.parent_requests += 1
        return self.client.fetch_comment_threads(video_id, page_token)

    def fetch_replies(
        self, video_id: str, parent_id: str, page_token: str | None = None
    ) -> Page[CommentRecord]:
        self.reply_requests += 1
        return self.client.fetch_replies(video_id, parent_id, page_token)


def store_video_titles(
    client: object, video_ids: tuple[str, ...], storage: RunStorage
) -> bool:
    fetch = getattr(client, "fetch_videos", None)
    if fetch is None:
        return False
    before = getattr(client, "request_counts", None)
    found: dict[str, VideoRecord] = {}
    interrupted = False
    try:
        for start in range(0, len(video_ids), MAX_VIDEO_IDS):
            videos = fetch(video_ids[start : start + MAX_VIDEO_IDS])
            if not isinstance(videos, tuple | list):
                break
            for video in videos:
                if isinstance(video, VideoRecord):
                    found.setdefault(video.video_id, video)
    except ApiError:
        pass
    except KeyboardInterrupt:
        interrupted = True
    with defer_interrupt(raise_after=False) as saving:
        try:
            after = getattr(client, "request_counts", None)
            if isinstance(before, RequestCounts) and isinstance(after, RequestCounts):
                counters = storage.report.counters
                storage.write_report(
                    RunReport.model_validate(
                        storage.report.model_dump()
                        | {
                            "counters": counters.model_copy(
                                update={
                                    "requests": counters.requests.model_copy(
                                        update={
                                            "videos": counters.requests.videos
                                            + after.videos
                                            - before.videos
                                        }
                                    )
                                }
                            )
                        }
                    )
                )
            videos = [found[video_id] for video_id in video_ids if video_id in found]
            if videos:
                storage.write_videos(videos)
        except StorageError:
            pass
    return interrupted or saving.requested


def run_video_collection(
    client: VideoClient,
    video_id: str,
    settings: CollectionSettings,
    *,
    on_progress: Callable[[RunReport], None] | None = None,
) -> RunReport:
    video_id = video_id.strip()
    if not video_id:
        raise InvalidRequestError("Нужен ID видео")
    with defer_interrupt(raise_after=False) as setup_interrupt:
        storage = RunStorage.create(settings)
    interrupted = setup_interrupt.requested or store_video_titles(
        client, (video_id,), storage
    )
    return _run_video_collection(
        client,
        video_id,
        settings,
        storage,
        finalize=True,
        interrupted=interrupted,
        on_progress=on_progress,
    )


def _run_video_collection(
    client: VideoClient,
    video_id: str,
    settings: CollectionSettings,
    storage: RunStorage,
    *,
    finalize: bool,
    interrupted: bool = False,
    seen_ids: set[str] | None = None,
    on_progress: Callable[[RunReport], None] | None = None,
    video_registered: bool = False,
) -> RunReport:
    previous = storage.report
    previous_counts = previous.counters
    operations = [
        OperationReport(operation=Operation.TOP_LEVEL_COMMENTS, video_id=video_id)
    ]
    tracked = _CountingClient(client)
    errors: list[ErrorRecord] = []
    counts_by_operation: dict[int, ItemCounts] = {0: ItemCounts()}
    if seen_ids is None:
        seen_ids = set()
    pending: tuple[CommentThread, ...] = ()
    pending_saved = False
    halt_reason: StopReason | None = None
    active_index = 0
    use_stored_counts = False

    def update(status: RunStatus) -> RunReport:
        item_counts = (
            storage.report.counters.item_counts
            if use_stored_counts
            else ItemCounts.model_validate(
                {
                    field: getattr(previous_counts.item_counts, field)
                    + sum(
                        getattr(counts, field)
                        for counts in counts_by_operation.values()
                    )
                    for field in ItemCounts.model_fields
                }
            )
        )
        counters = RunCounters.model_validate(
            storage.report.counters.model_dump()
            | {
                "videos_found": previous_counts.videos_found
                + (0 if video_registered else 1),
                "videos_processed": previous_counts.videos_processed
                + int(operations[0].stop_reason is not None),
                "requests": RequestCounts.model_validate(
                    {
                        name: getattr(previous_counts.requests, name)
                        + getattr(tracked.counts, name)
                        for name in RequestCounts.model_fields
                    }
                ),
                "item_counts": item_counts,
            }
        )
        report = RunReport.model_validate(
            storage.report.model_dump()
            | {
                "status": status,
                "finished_at": None
                if status == RunStatus.RUNNING
                else datetime.now(UTC),
                "operations": previous.operations + tuple(operations),
                "counters": counters,
                "errors": previous.errors + tuple(errors),
                "data_errors": bool(item_counts.invalid_records),
            }
        )
        storage.write_report(report)
        if on_progress is not None:
            on_progress(report)
        return report

    def save_parent_page(page: tuple[CommentThread, ...]) -> None:
        nonlocal pending, pending_saved
        pending = page
        pending_saved = False
        storage.append_comments(tuple(thread.comment for thread in page))
        pending_saved = True

    def save_reply_progress(counts: ItemCounts) -> None:
        counts_by_operation[active_index] = counts
        operations[active_index] = operations[active_index].model_copy(
            update={"collected": counts.saved_comments}
        )
        update(RunStatus.RUNNING)

    def save_parent_progress(counts: ItemCounts) -> StopReason | None:
        nonlocal active_index, pending, halt_reason
        counts_by_operation[0] = counts
        operations[0] = operations[0].model_copy(
            update={"collected": counts.saved_comments}
        )
        update(RunStatus.RUNNING)
        for thread in pending:
            parent_id = thread.comment.comment_id
            operations.append(
                OperationReport(
                    operation=Operation.REPLIES, video_id=video_id, parent_id=parent_id
                )
            )
            active_index = len(operations) - 1
            if not settings.include_replies:
                reason = StopReason.SKIPPED
            elif thread.total_reply_count == 0:
                reason = StopReason.EXHAUSTED
            else:
                reason = halt_reason
            if reason is not None:
                operations[active_index] = operations[active_index].model_copy(
                    update={"stop_reason": reason}
                )
                update(RunStatus.RUNNING)
                active_index = 0
                continue
            update(RunStatus.RUNNING)
            result = collect_replies(
                tracked,
                video_id,
                parent_id,
                settings,
                storage.append_comments,
                on_invalid=storage.append_invalid_records,
                on_progress=save_reply_progress,
                seen_ids=seen_ids,
            )
            operations[active_index] = result.operation
            counts_by_operation[active_index] = result.item_counts
            errors.extend(result.errors)
            if result.operation.stop_reason == StopReason.QUOTA_EXCEEDED:
                halt_reason = StopReason.QUOTA_EXCEEDED
            elif any(error.reason == "accessDenied" for error in result.errors):
                halt_reason = StopReason.ERROR
            update(RunStatus.RUNNING)
            active_index = 0
        pending = ()
        return halt_reason

    phase = Operation.STORAGE
    try:
        if interrupted:
            raise KeyboardInterrupt
        update(RunStatus.RUNNING)
        result = collect_top_level_comments(
            tracked,
            video_id,
            settings,
            save_parent_page,
            on_invalid=storage.append_invalid_records,
            on_progress=save_parent_progress,
            seen_ids=seen_ids,
        )
        operations[0] = result.operation
        counts_by_operation[0] = result.item_counts
        errors.extend(result.errors)
        update(RunStatus.RUNNING)
        if finalize:
            phase = Operation.EXPORT
            storage.export_comments()
    except KeyboardInterrupt:
        use_stored_counts = True
        for index, operation in enumerate(operations):
            if operation.stop_reason is not None:
                continue
            collected = (
                storage.report.counters.top_level_comments
                - previous_counts.top_level_comments
                if index == 0
                else storage.report.counters.replies
                - previous_counts.replies
                - sum(
                    other.collected
                    for other_index, other in enumerate(operations)
                    if other_index != index and other.operation == Operation.REPLIES
                )
            )
            operations[index] = operation.model_copy(
                update={"stop_reason": StopReason.INTERRUPTED, "collected": collected}
            )
        known_parents = {operation.parent_id for operation in operations[1:]}
        pending_count = (
            len(pending)
            if pending_saved
            else max(
                0,
                storage.report.counters.top_level_comments
                - previous_counts.top_level_comments
                - counts_by_operation[0].saved_comments,
            )
        )
        for thread in pending[:pending_count]:
            parent_id = thread.comment.comment_id
            if parent_id in known_parents:
                continue
            reason = (
                StopReason.INTERRUPTED
                if settings.include_replies
                else StopReason.SKIPPED
            )
            if settings.include_replies and thread.total_reply_count == 0:
                reason = StopReason.EXHAUSTED
            operations.append(
                OperationReport(
                    operation=Operation.REPLIES,
                    video_id=video_id,
                    parent_id=parent_id,
                    stop_reason=reason,
                )
            )
        try:
            update(RunStatus.INTERRUPTED)
        except StorageError:
            errors.append(
                ErrorRecord(
                    operation=Operation.STORAGE,
                    video_id=video_id,
                    reason="reportWriteFailed",
                )
            )
        if "comments" not in storage.report.files:
            try:
                storage.export_comments()
            except StorageError:
                errors.append(
                    ErrorRecord(
                        operation=Operation.EXPORT,
                        video_id=video_id,
                        reason="exportFailed",
                    )
                )
        return update(RunStatus.INTERRUPTED)
    except StorageError:
        use_stored_counts = True
        active = operations[active_index]
        if active.stop_reason is None:
            collected = (
                storage.report.counters.top_level_comments
                - previous_counts.top_level_comments
                if active_index == 0
                else (
                    storage.report.counters.replies
                    - previous_counts.replies
                    - sum(
                        operation.collected
                        for index, operation in enumerate(operations)
                        if index != active_index
                        and operation.operation == Operation.REPLIES
                    )
                )
            )
            operations[active_index] = active.model_copy(
                update={"stop_reason": StopReason.ERROR, "collected": collected}
            )
        if operations[0].stop_reason is None:
            operations[0] = operations[0].model_copy(
                update={
                    "stop_reason": StopReason.ERROR,
                    "collected": storage.report.counters.top_level_comments
                    - previous_counts.top_level_comments,
                }
            )
        errors.append(
            ErrorRecord(
                operation=phase,
                video_id=video_id,
                parent_id=active.parent_id if phase == Operation.STORAGE else None,
                reason="exportFailed" if phase == Operation.EXPORT else "storageFailed",
            )
        )
        status = (
            RunStatus.PARTIAL
            if storage.report.counters.top_level_comments or storage.report.data_errors
            else RunStatus.FAILED
        )
        return update(status)

    if not finalize:
        return update(RunStatus.RUNNING)
    successful = {StopReason.EXHAUSTED, StopReason.LIMIT_REACHED, StopReason.SKIPPED}
    if (
        not storage.report.data_errors
        and not errors
        and all(op.stop_reason in successful for op in operations)
    ):
        status = RunStatus.COMPLETED
    else:
        status = (
            RunStatus.PARTIAL
            if storage.report.counters.top_level_comments or storage.report.data_errors
            else RunStatus.FAILED
        )
    return update(status)
