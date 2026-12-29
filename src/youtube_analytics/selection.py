from collections.abc import Callable
from dataclasses import dataclass

from youtube_analytics.errors import (
    AccessError,
    InvalidRequestError,
    QuotaExceededError,
)
from youtube_analytics.models import (
    CandidateDecision,
    CollectionSettings,
    CommentCollectionResult,
    ErrorRecord,
    Operation,
    SearchHit,
    SearchQuery,
    StopReason,
    VideoRecord,
)
from youtube_analytics.search import (
    SearchCandidates,
    SearchClient,
    SearchFailure,
    SearchMatch,
)


@dataclass(frozen=True)
class VideoOutcome:
    parents: CommentCollectionResult
    replies: tuple[CommentCollectionResult, ...] = ()

    @property
    def usable(self) -> bool:
        return (
            self.parents.operation.collected > 0
            and self.parents.operation.stop_reason
            in (StopReason.EXHAUSTED, StopReason.LIMIT_REACHED)
            and not self.parents.errors
        )

    @property
    def halt_reason(self) -> StopReason | None:
        results = (self.parents, *self.replies)
        if any(
            result.operation.stop_reason == StopReason.QUOTA_EXCEEDED
            for result in results
        ):
            return StopReason.QUOTA_EXCEEDED
        if any(
            error.reason == "accessDenied"
            for result in results
            for error in result.errors
        ):
            return StopReason.ERROR
        if any(
            result.operation.stop_reason == StopReason.INTERRUPTED for result in results
        ):
            return StopReason.INTERRUPTED
        return None


@dataclass(frozen=True)
class QuerySelection:
    query: SearchQuery
    target: int | None
    usable_video_ids: tuple[str, ...]
    stop_reason: StopReason

    @property
    def shortfall(self) -> int | None:
        if self.target is None:
            return None
        return max(0, self.target - len(self.usable_video_ids))


@dataclass(frozen=True)
class SearchSelectionResult:
    videos: tuple[VideoRecord, ...]
    hits: tuple[SearchHit, ...]
    outcomes: tuple[VideoOutcome, ...]
    queries: tuple[QuerySelection, ...]
    decisions: tuple[CandidateDecision, ...]
    search_errors: tuple[ErrorRecord, ...]


def select_search_videos(
    client: SearchClient,
    queries: tuple[SearchQuery, ...],
    settings: CollectionSettings,
    collect_video: Callable[[VideoRecord], VideoOutcome],
    on_decision: Callable[[CandidateDecision], None] | None = None,
    *,
    on_candidate: Callable[[SearchMatch], None] | None = None,
    on_search_failure: Callable[[SearchFailure], None] | None = None,
    on_query_stop: Callable[[str, StopReason], None] | None = None,
) -> SearchSelectionResult:
    search = SearchCandidates(
        client,
        queries,
        settings,
        on_exhausted=lambda query_id: record_stop(query_id, StopReason.EXHAUSTED),
    )
    outcomes: dict[str, VideoOutcome] = {}
    usable: dict[str, list[str]] = {query.query_id: [] for query in queries}
    stops: dict[str, StopReason] = {}
    decisions = []
    search_errors = []
    target = settings.max_videos_per_language
    search_halt = None

    def record_stop(query_id: str, reason: StopReason) -> None:
        stops[query_id] = reason
        if on_query_stop is not None:
            on_query_stop(query_id, reason)

    def stop_remaining(reason: StopReason) -> None:
        for query in queries:
            if query.query_id not in stops:
                record_stop(
                    query.query_id,
                    StopReason.EXHAUSTED
                    if query.query_id in search.exhausted_query_ids
                    else reason,
                )

    for event in search:
        if isinstance(event, SearchFailure):
            error = event.error
            reason = (
                StopReason.QUOTA_EXCEEDED
                if isinstance(error, QuotaExceededError)
                else StopReason.ERROR
            )
            record_stop(event.query_id, reason)
            search_errors.append(
                ErrorRecord(
                    operation=Operation.SEARCH,
                    query_id=event.query_id,
                    code=error.code,
                    reason=error.reason or "apiError",
                )
            )
            if on_search_failure is not None:
                on_search_failure(event)
            if isinstance(error, AccessError):
                stop_remaining(reason)
                break
            if isinstance(error, QuotaExceededError):
                search_halt = reason
                search.stop_requests()
            continue

        candidate = event.candidate
        if on_candidate is not None:
            on_candidate(event)
        if not event.first_query_hit:
            continue
        video_id = candidate.video.video_id
        query_id = candidate.hit.query_id
        reused = video_id in outcomes
        halt = None
        if not candidate.within_period:
            decision = CandidateDecision(hit=candidate.hit, reason="outsidePeriod")
        else:
            if not reused:
                outcome = collect_video(candidate.video)
                if (
                    outcome.parents.operation.operation != Operation.TOP_LEVEL_COMMENTS
                    or outcome.parents.operation.video_id != video_id
                ):
                    raise InvalidRequestError(
                        "Результат сбора относится к другому видео"
                    )
                outcomes[video_id] = outcome
            outcome = outcomes[video_id]
            if outcome.usable:
                usable[query_id].append(video_id)
                reason = "usable"
            elif outcome.parents.operation.stop_reason == StopReason.DISABLED:
                reason = "commentsDisabled"
            elif outcome.parents.operation.stop_reason == StopReason.UNAVAILABLE:
                reason = "videoUnavailable"
            elif (
                outcome.parents.operation.stop_reason
                in (
                    StopReason.EXHAUSTED,
                    StopReason.LIMIT_REACHED,
                )
                and not outcome.parents.errors
            ):
                reason = "noComments"
            else:
                reason = "incompleteComments"
            decision = CandidateDecision(
                hit=candidate.hit, reason=reason, reused=reused
            )
            halt = outcome.halt_reason
        decisions.append(decision)
        if on_decision is not None:
            on_decision(decision)
        if target is not None and len(usable[query_id]) >= target:
            record_stop(query_id, StopReason.LIMIT_REACHED)
            search.stop_query(query_id)
        if halt is not None:
            stop_remaining(halt)
            break

    return SearchSelectionResult(
        videos=search.videos,
        hits=search.hits,
        outcomes=tuple(outcomes.values()),
        queries=tuple(
            QuerySelection(
                query=query,
                target=target,
                usable_video_ids=tuple(usable[query.query_id]),
                stop_reason=stops.get(
                    query.query_id,
                    StopReason.EXHAUSTED
                    if query.query_id in search.exhausted_query_ids
                    else search_halt or StopReason.EXHAUSTED,
                ),
            )
            for query in queries
        ),
        decisions=tuple(decisions),
        search_errors=tuple(search_errors),
    )
