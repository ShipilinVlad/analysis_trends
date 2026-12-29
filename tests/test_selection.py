from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from youtube_analytics.collector import collect_top_level_comments
from youtube_analytics.errors import (
    AccessError,
    ApiError,
    InvalidRequestError,
    QuotaExceededError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentCollectionResult,
    CommentRecord,
    CommentThread,
    ErrorRecord,
    ItemCounts,
    Operation,
    OperationReport,
    Page,
    SearchQuery,
    StopReason,
    VideoRecord,
)
from youtube_analytics.selection import VideoOutcome, select_search_videos


def video(name: str) -> VideoRecord:
    return VideoRecord(
        video_id=name, title=name, published_at=datetime(2026, 11, 11, tzinfo=UTC)
    )


def outcome(name: str, count=1, stop=StopReason.EXHAUSTED, errors=()) -> VideoOutcome:
    return VideoOutcome(
        CommentCollectionResult(
            operation=OperationReport(
                operation=Operation.TOP_LEVEL_COMMENTS,
                video_id=name,
                collected=count,
                stop_reason=stop,
            ),
            errors=errors,
        )
    )


@pytest.fixture
def queries():
    return (
        SearchQuery(query_id="ru", language_hint="ru", text="тест"),
        SearchQuery(query_id="en", language_hint="en", text="test"),
    )


def test_replaces_empty_and_incomplete_videos_until_target(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("empty"), video("partial")), next_page_token="next"),
        Page(items=(video("good"), video("unused"))),
    ]
    collect = Mock(
        side_effect=[
            outcome("empty", 0),
            outcome("partial", 2, StopReason.ERROR),
            outcome("good"),
        ]
    )
    result = select_search_videos(
        client, queries[:1], CollectionSettings(max_videos_per_language=1), collect
    )
    assert [call.args[0].video_id for call in collect.call_args_list] == [
        "empty",
        "partial",
        "good",
    ]
    assert result.queries[0].usable_video_ids == ("good",)
    assert result.queries[0].shortfall == 0
    assert result.queries[0].stop_reason == StopReason.LIMIT_REACHED
    assert [item.reason for item in result.decisions] == [
        "noComments",
        "incompleteComments",
        "usable",
    ]
    assert len(result.outcomes) == 3


def test_shared_usable_video_counts_for_both_queries_once(queries) -> None:
    client = Mock()
    client.search_videos.return_value = Page(
        items=(video("shared"),), next_page_token="unused"
    )
    collect = Mock(return_value=outcome("shared"))
    result = select_search_videos(
        client, queries, CollectionSettings(max_videos_per_language=1), collect
    )
    collect.assert_called_once()
    assert [query.usable_video_ids for query in result.queries] == [
        ("shared",),
        ("shared",),
    ]
    assert len(result.hits) == 2
    assert [item.reused for item in result.decisions] == [False, True]
    assert client.search_videos.call_count == 2


def test_shared_unusable_video_is_not_collected_again(queries) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("empty"), video("empty")))
    collect = Mock(return_value=outcome("empty", 0))
    result = select_search_videos(client, queries, CollectionSettings(), collect)
    collect.assert_called_once()
    assert len(result.decisions) == 2
    assert all(query.shortfall == 10 for query in result.queries)
    assert all(query.stop_reason == StopReason.EXHAUSTED for query in result.queries)


def test_all_has_no_numeric_shortfall_and_walks_to_end(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("one"),), next_page_token="next"),
        Page(items=(video("two"),)),
    ]
    result = select_search_videos(
        client,
        queries[:1],
        CollectionSettings(max_videos_per_language=None),
        lambda item: outcome(item.video_id),
    )
    assert result.queries[0].usable_video_ids == ("one", "two")
    assert result.queries[0].shortfall is None
    assert result.queries[0].stop_reason == StopReason.EXHAUSTED


@pytest.mark.parametrize("stop", [StopReason.DISABLED, StopReason.UNAVAILABLE])
def test_unavailable_video_is_replaced(queries, stop) -> None:
    client = Mock()
    client.search_videos.return_value = Page(
        items=(video("unavailable"), video("good"))
    )
    collect = Mock(side_effect=[outcome("unavailable", 0, stop), outcome("good")])
    result = select_search_videos(
        client, queries[:1], CollectionSettings(max_videos_per_language=1), collect
    )
    assert result.queries[0].usable_video_ids == ("good",)
    assert result.decisions[0].reason == (
        "commentsDisabled" if stop == StopReason.DISABLED else "videoUnavailable"
    )


def test_data_errors_and_local_reply_error_do_not_disqualify_saved_parents(
    queries,
) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("one"),))
    parents = outcome("one").parents.model_copy(
        update={
            "item_counts": ItemCounts(
                received_items=2, saved_comments=1, invalid_records=1
            )
        }
    )
    reply = CommentCollectionResult(
        operation=OperationReport(
            operation=Operation.REPLIES,
            video_id="one",
            parent_id="p",
            stop_reason=StopReason.ERROR,
        ),
        errors=(
            ErrorRecord(
                operation=Operation.REPLIES,
                video_id="one",
                parent_id="p",
                reason="temporaryError",
            ),
        ),
    )
    result = select_search_videos(
        client,
        queries[:1],
        CollectionSettings(),
        Mock(return_value=VideoOutcome(parents, (reply,))),
    )
    assert result.queries[0].usable_video_ids == ("one",)
    assert result.outcomes[0].parents.item_counts.invalid_records == 1
    assert result.outcomes[0].replies[0].errors == reply.errors


def test_exhausted_query_keeps_its_reason_when_other_query_later_hits_quota(
    queries,
) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(),
        Page(items=(video("one"), video("quota"))),
    ]
    collect = Mock(
        side_effect=[outcome("one"), outcome("quota", 0, StopReason.QUOTA_EXCEEDED)]
    )
    result = select_search_videos(client, queries, CollectionSettings(), collect)
    assert result.queries[0].stop_reason == StopReason.EXHAUSTED
    assert result.queries[1].stop_reason == StopReason.QUOTA_EXCEEDED


def test_wrong_video_result_is_rejected(queries) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("one"),))
    with pytest.raises(InvalidRequestError):
        select_search_videos(
            client, queries, CollectionSettings(), Mock(return_value=outcome("other"))
        )


@pytest.mark.parametrize(
    "failure", [QuotaExceededError("quota"), AccessError("access")]
)
def test_global_search_failure_does_not_start_other_search(queries, failure) -> None:
    client = Mock()
    client.search_videos.side_effect = failure
    collect = Mock()
    result = select_search_videos(client, queries, CollectionSettings(), collect)
    collect.assert_not_called()
    assert client.search_videos.call_count == 1
    assert result.search_errors[0].query_id == "ru"
    assert all(query.shortfall == 10 for query in result.queries)


def test_search_quota_still_collects_buffered_candidates(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [
        Page(items=(video("ru1"),), next_page_token="next"),
        Page(items=(video("en1"), video("en2")), next_page_token="blocked"),
        QuotaExceededError("quota"),
    ]
    result = select_search_videos(
        client, queries, CollectionSettings(), lambda item: outcome(item.video_id)
    )
    assert [item.parents.operation.video_id for item in result.outcomes] == [
        "ru1",
        "en1",
        "en2",
    ]
    assert all(
        query.stop_reason == StopReason.QUOTA_EXCEEDED for query in result.queries
    )
    assert client.search_videos.call_count == 3


def test_local_search_error_allows_other_query_to_finish(queries) -> None:
    client = Mock()
    client.search_videos.side_effect = [ApiError("error"), Page(items=(video("en1"),))]
    result = select_search_videos(
        client, queries, CollectionSettings(), lambda item: outcome(item.video_id)
    )
    assert result.queries[0].stop_reason == StopReason.ERROR
    assert result.queries[1].stop_reason == StopReason.EXHAUSTED
    assert result.queries[1].usable_video_ids == ("en1",)


@pytest.mark.parametrize(
    "reason,stop",
    [("quotaExceeded", StopReason.QUOTA_EXCEEDED), ("accessDenied", StopReason.ERROR)],
)
def test_reply_global_failure_stops_requests_but_keeps_parent_usability(
    queries, reason, stop
) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("one"), video("unused")))
    parents = outcome("one").parents
    reply = CommentCollectionResult(
        operation=OperationReport(
            operation=Operation.REPLIES, video_id="one", parent_id="p", stop_reason=stop
        ),
        errors=(
            ErrorRecord(
                operation=Operation.REPLIES,
                video_id="one",
                parent_id="p",
                reason=reason,
            ),
        ),
    )
    collect = Mock(return_value=VideoOutcome(parents, (reply,)))
    result = select_search_videos(client, queries, CollectionSettings(), collect)
    collect.assert_called_once()
    assert result.queries[0].usable_video_ids == ("one",)
    assert all(query.stop_reason == stop for query in result.queries)
    assert client.search_videos.call_count == 1


def test_outside_period_is_reported_without_collection(queries) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("outside"),))
    collect = Mock()
    decisions = []
    result = select_search_videos(
        client,
        queries[:1],
        CollectionSettings(video_published_to=datetime(2026, 11, 11, tzinfo=UTC)),
        collect,
        decisions.append,
    )
    collect.assert_not_called()
    assert result.decisions[0].reason == "outsidePeriod"
    assert tuple(decisions) == result.decisions


@pytest.mark.parametrize("text", ["", "   ", "http://example.com", "Реклама"])
def test_actual_parent_collection_keeps_empty_and_spam_texts_usable(
    queries, text
) -> None:
    client = Mock()
    client.search_videos.return_value = Page(items=(video("one"),))
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    record = CommentRecord(
        comment_id="p",
        video_id="one",
        text=text,
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )
    client.fetch_comment_threads.return_value = Page(
        items=(CommentThread(comment=record),)
    )
    saved = []
    settings = CollectionSettings()

    def collect(item):
        return VideoOutcome(
            collect_top_level_comments(client, item.video_id, settings, saved.extend)
        )

    result = select_search_videos(client, queries[:1], settings, collect)
    assert result.queries[0].usable_video_ids == ("one",)
    assert saved[0].comment.text == text
