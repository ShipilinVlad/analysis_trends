from collections.abc import Callable
from datetime import UTC, datetime

from youtube_analytics.errors import InvalidRequestError, StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import (
    CollectionSettings,
    ErrorRecord,
    Operation,
    OperationReport,
    RunCounters,
    RunReport,
    RunStatus,
    StopReason,
)
from youtube_analytics.runner import (
    VideoClient,
    _CountingClient,
    _run_video_collection,
    store_video_titles,
)
from youtube_analytics.storage import RunStorage
from youtube_analytics.video_input import parse_video_id


def run_video_group(
    client: VideoClient,
    video_ids: tuple[str, ...],
    settings: CollectionSettings,
    *,
    on_progress: Callable[[RunReport], None] | None = None,
) -> RunReport:
    video_ids = tuple(dict.fromkeys(parse_video_id(value) for value in video_ids))
    if not video_ids:
        raise InvalidRequestError("Список видео не должен быть пустым")
    tracked = _CountingClient(client)
    with defer_interrupt(raise_after=False) as setup_interrupt:
        storage = RunStorage.create(settings)
        storage.write_report(
            RunReport.model_validate(
                storage.report.model_dump()
                | {
                    "requested_video_ids": video_ids,
                    "counters": RunCounters(videos_found=len(video_ids)),
                }
            )
        )
    seen_ids: set[str] = set()
    halt = None

    def checkpoint(**changes) -> RunReport:
        report = RunReport.model_validate(
            storage.report.model_dump()
            | {
                "counters": storage.report.counters.model_copy(
                    update={"requests": tracked.counts}
                ),
            }
            | changes
        )
        storage.write_report(report)
        if on_progress is not None:
            on_progress(report)
        return report

    try:
        if setup_interrupt.requested or store_video_titles(client, video_ids, storage):
            raise KeyboardInterrupt
        checkpoint()
        for video_id in video_ids:
            operation_offset = len(storage.report.operations)
            error_offset = len(storage.report.errors)
            report = _run_video_collection(
                tracked,
                video_id,
                settings,
                storage,
                finalize=False,
                seen_ids=seen_ids,
                on_progress=on_progress,
                video_registered=True,
            )
            if report.status == RunStatus.INTERRUPTED:
                halt = StopReason.INTERRUPTED
            elif report.status != RunStatus.RUNNING:
                halt = StopReason.ERROR
            elif any(
                operation.stop_reason == StopReason.QUOTA_EXCEEDED
                for operation in report.operations[operation_offset:]
            ):
                halt = StopReason.QUOTA_EXCEEDED
            elif any(
                error.reason == "accessDenied" for error in report.errors[error_offset:]
            ):
                halt = StopReason.ERROR
            if halt is not None:
                break
    except KeyboardInterrupt:
        halt = StopReason.INTERRUPTED
    except StorageError:
        halt = StopReason.ERROR
        if not any(
            error.operation == Operation.STORAGE for error in storage.report.errors
        ):
            checkpoint(
                errors=storage.report.errors
                + (ErrorRecord(operation=Operation.STORAGE, reason="storageFailed"),)
            )

    if halt is not None:
        recorded = {
            operation.video_id
            for operation in storage.report.operations
            if operation.operation == Operation.TOP_LEVEL_COMMENTS
        }
        checkpoint(
            operations=storage.report.operations
            + tuple(
                OperationReport(
                    operation=Operation.TOP_LEVEL_COMMENTS,
                    video_id=video_id,
                    stop_reason=halt,
                )
                for video_id in video_ids
                if video_id not in recorded
            )
        )
    successful = {StopReason.EXHAUSTED, StopReason.LIMIT_REACHED, StopReason.SKIPPED}
    if halt == StopReason.INTERRUPTED:
        status = RunStatus.INTERRUPTED
    elif (
        halt is None
        and not storage.report.errors
        and not storage.report.data_errors
        and all(
            operation.stop_reason in successful
            for operation in storage.report.operations
        )
    ):
        status = RunStatus.COMPLETED
    else:
        status = (
            RunStatus.PARTIAL
            if storage.report.counters.top_level_comments or storage.report.data_errors
            else RunStatus.FAILED
        )

    if status != RunStatus.INTERRUPTED or "comments" not in storage.report.files:
        try:
            storage.export_comments()
        except KeyboardInterrupt:
            status = RunStatus.INTERRUPTED
        except StorageError:
            if status != RunStatus.INTERRUPTED:
                status = (
                    RunStatus.PARTIAL
                    if storage.report.counters.top_level_comments
                    or storage.report.data_errors
                    else RunStatus.FAILED
                )
            checkpoint(
                errors=storage.report.errors
                + (ErrorRecord(operation=Operation.EXPORT, reason="exportFailed"),)
            )
    return checkpoint(status=status, finished_at=datetime.now(UTC))
