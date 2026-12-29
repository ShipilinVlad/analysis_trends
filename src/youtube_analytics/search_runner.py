from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from youtube_analytics.errors import InvalidRequestError, StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import (
    CandidateDecision,
    CollectionSettings,
    CommentCollectionResult,
    ErrorRecord,
    Operation,
    OperationReport,
    Page,
    RequestCounts,
    RunCounters,
    RunReport,
    RunStatus,
    SearchHit,
    SearchQuery,
    SearchQueryResult,
    StopReason,
    VideoRecord,
)
from youtube_analytics.runner import VideoClient, _CountingClient, _run_video_collection
from youtube_analytics.search import SearchClient, SearchFailure, SearchMatch
from youtube_analytics.selection import VideoOutcome, select_search_videos
from youtube_analytics.storage import RunStorage


class SearchVideoClient(SearchClient, VideoClient, Protocol):
    pass


@dataclass
class _CountingSearchClient(_CountingClient):
    client: SearchVideoClient
    search_requests: int = 0

    @property
    def counts(self) -> RequestCounts:
        counts = super().counts
        if self._baseline is not None:
            return counts
        return counts.model_copy(update={"search": self.search_requests})

    def search_videos(
        self,
        query: SearchQuery,
        settings: CollectionSettings,
        page_token: str | None = None,
    ) -> Page[VideoRecord]:
        self.search_requests += 1
        return self.client.search_videos(query, settings, page_token)


def run_search_collection(
    client: SearchVideoClient,
    queries: tuple[SearchQuery, ...],
    settings: CollectionSettings,
    *,
    on_progress: Callable[[RunReport], None] | None = None,
) -> RunReport:
    if not queries or len({query.query_id for query in queries}) != len(queries):
        raise InvalidRequestError("Нужны поисковые запросы с уникальными ID")
    tracked = _CountingSearchClient(client)
    with defer_interrupt(raise_after=False) as setup_interrupt:
        storage = RunStorage.create(settings)
    videos: dict[str, VideoRecord] = {}
    hits: dict[tuple[str, str], SearchHit] = {}
    seen_ids: set[str] = set()
    query_results = {
        query.query_id: SearchQueryResult(
            query_id=query.query_id,
            target=settings.max_videos_per_language,
            shortfall=settings.max_videos_per_language,
        )
        for query in queries
    }
    candidates: list[CandidateDecision] = []

    def checkpoint(**changes) -> RunReport:
        counters = RunCounters.model_validate(
            storage.report.counters.model_dump()
            | {"requests": tracked.counts, "videos_found": len(videos)}
        )
        report = RunReport.model_validate(
            storage.report.model_dump()
            | {
                "queries": queries,
                "search_results": tuple(query_results.values()),
                "candidates": tuple(candidates),
                "counters": counters,
            }
            | changes
        )
        storage.write_report(report)
        if on_progress is not None:
            on_progress(report)
        return report

    def receive_candidate(event: SearchMatch) -> None:
        candidate = event.candidate
        videos.setdefault(candidate.video.video_id, candidate.video)
        hits.setdefault((candidate.hit.query_id, candidate.hit.video_id), candidate.hit)
        storage.write_search_results(tuple(videos.values()), tuple(hits.values()))
        operations = list(storage.report.operations)
        for index, query in enumerate(queries):
            operations[index] = operations[index].model_copy(
                update={
                    "collected": sum(
                        hit.query_id == query.query_id for hit in hits.values()
                    )
                }
            )
        checkpoint(operations=tuple(operations))

    def collect_video(video: VideoRecord) -> VideoOutcome:
        operation_offset = len(storage.report.operations)
        error_offset = len(storage.report.errors)
        report = _run_video_collection(
            tracked,
            video.video_id,
            settings,
            storage,
            finalize=False,
            seen_ids=seen_ids,
            on_progress=on_progress,
            video_registered=True,
        )
        if report.status == RunStatus.INTERRUPTED:
            raise KeyboardInterrupt
        if report.status != RunStatus.RUNNING:
            raise StorageError("Не удалось сохранить результаты сбора видео")
        errors = report.errors[error_offset:]
        results = tuple(
            CommentCollectionResult(
                operation=operation,
                errors=tuple(
                    error
                    for error in errors
                    if error.operation == operation.operation
                    and error.parent_id == operation.parent_id
                ),
            )
            for operation in report.operations[operation_offset:]
        )
        return VideoOutcome(parents=results[0], replies=results[1:])

    def receive_decision(decision: CandidateDecision) -> None:
        candidates.append(decision)
        current = query_results[decision.hit.query_id]
        if decision.reason == "usable":
            ids = (*current.usable_video_ids, decision.hit.video_id)
            shortfall = (
                None if current.target is None else max(0, current.target - len(ids))
            )
            query_results[current.query_id] = current.model_copy(
                update={
                    "usable_video_ids": ids,
                    "shortfall": shortfall,
                    "stop_reason": StopReason.LIMIT_REACHED if shortfall == 0 else None,
                }
            )
        checkpoint()

    def finish_searches(reason: StopReason) -> tuple[OperationReport, ...]:
        searches = {
            operation.query_id: operation
            for operation in storage.report.operations
            if operation.operation == Operation.SEARCH
        }
        operations = [
            searches.get(query.query_id)
            or OperationReport(operation=Operation.SEARCH, query_id=query.query_id)
            for query in queries
        ] + [
            operation
            for operation in storage.report.operations
            if operation.operation != Operation.SEARCH
        ]
        for index, query in enumerate(queries):
            current = query_results[query.query_id]
            if current.stop_reason is None:
                current = current.model_copy(update={"stop_reason": reason})
                query_results[query.query_id] = current
            operations[index] = operations[index].model_copy(
                update={
                    "stop_reason": current.stop_reason,
                    "collected": sum(
                        hit.query_id == query.query_id for hit in hits.values()
                    ),
                }
            )
        return tuple(operations)

    def receive_search_failure(event: SearchFailure) -> None:
        checkpoint(
            errors=storage.report.errors
            + (
                ErrorRecord(
                    operation=Operation.SEARCH,
                    query_id=event.query_id,
                    code=event.error.code,
                    reason=event.error.reason or "apiError",
                ),
            )
        )

    def receive_query_stop(query_id: str, reason: StopReason) -> None:
        query_results[query_id] = query_results[query_id].model_copy(
            update={"stop_reason": reason}
        )
        operations = tuple(
            operation.model_copy(update={"stop_reason": reason})
            if operation.operation == Operation.SEARCH
            and operation.query_id == query_id
            else operation
            for operation in storage.report.operations
        )
        checkpoint(operations=operations)

    status = RunStatus.RUNNING
    try:
        checkpoint(
            operations=tuple(
                OperationReport(operation=Operation.SEARCH, query_id=query.query_id)
                for query in queries
            )
        )
        storage.write_search_results((), ())
        if setup_interrupt.requested:
            raise KeyboardInterrupt
        result = select_search_videos(
            tracked,
            queries,
            settings,
            collect_video,
            receive_decision,
            on_candidate=receive_candidate,
            on_search_failure=receive_search_failure,
            on_query_stop=receive_query_stop,
        )
        for query in result.queries:
            query_results[query.query.query_id] = SearchQueryResult(
                query_id=query.query.query_id,
                target=query.target,
                usable_video_ids=query.usable_video_ids,
                shortfall=query.shortfall,
                stop_reason=query.stop_reason,
            )
        checkpoint(
            operations=finish_searches(StopReason.EXHAUSTED),
        )
        successful = {
            StopReason.EXHAUSTED,
            StopReason.LIMIT_REACHED,
            StopReason.SKIPPED,
        }
        if (
            not storage.report.errors
            and not storage.report.data_errors
            and all(
                operation.stop_reason in successful
                for operation in storage.report.operations
            )
            and all(not query.shortfall for query in query_results.values())
        ):
            status = RunStatus.COMPLETED
        else:
            status = (
                RunStatus.PARTIAL
                if videos or storage.report.data_errors or not storage.report.errors
                else RunStatus.FAILED
            )
    except KeyboardInterrupt:
        status = RunStatus.INTERRUPTED
        checkpoint(operations=finish_searches(StopReason.INTERRUPTED))
    except StorageError:
        status = (
            RunStatus.PARTIAL
            if videos or storage.report.data_errors
            else RunStatus.FAILED
        )
        errors = storage.report.errors
        if not any(error.operation == Operation.STORAGE for error in errors):
            errors += (
                ErrorRecord(operation=Operation.STORAGE, reason="storageFailed"),
            )
        checkpoint(operations=finish_searches(StopReason.ERROR), errors=errors)

    try:
        storage.export_comments()
    except KeyboardInterrupt:
        status = RunStatus.INTERRUPTED
    except StorageError:
        if status != RunStatus.INTERRUPTED:
            status = (
                RunStatus.PARTIAL
                if videos or storage.report.data_errors
                else RunStatus.FAILED
            )
        checkpoint(
            errors=storage.report.errors
            + (ErrorRecord(operation=Operation.EXPORT, reason="exportFailed"),)
        )
    return checkpoint(status=status, finished_at=datetime.now(UTC))
