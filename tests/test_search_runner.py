import json
import signal
from datetime import UTC, datetime
from pathlib import Path

import pytest

from youtube_analytics.errors import (
    ApiError,
    QuotaExceededError,
    StorageError,
    VideoUnavailableError,
)
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    CommentThread,
    InvalidRecord,
    Operation,
    Page,
    RecordIssue,
    RequestCounts,
    RunReport,
    RunStatus,
    SearchQuery,
    StopReason,
    VideoRecord,
)
from youtube_analytics.search_runner import run_search_collection
from youtube_analytics.storage import RunStorage, iter_comments


def video(name):
    return VideoRecord(
        video_id=name, title=name, published_at=datetime(2026, 11, 11, tzinfo=UTC)
    )


def comment(name, video_id, parent_id=None):
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=name,
        video_id=video_id,
        parent_id=parent_id,
        text="",
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def parent(name, replies=0):
    return CommentThread(comment=comment(f"p-{name}", name), total_reply_count=replies)


class Client:
    def __init__(self, output, search, parents, replies=None):
        self.output = output
        self.search = search
        self.parents = parents
        self.replies = replies or {}
        self.calls = []

    def _check_report(self):
        paths = list(self.output.glob("*/report.json"))
        assert len(paths) == 1
        report = RunReport.model_validate_json(paths[0].read_text())
        assert report.status == RunStatus.RUNNING
        assert report.queries
        assert report.settings.output_dir == self.output
        return report

    def search_videos(self, query, settings, page_token=None):
        self._check_report()
        self.calls.append(("search", query.query_id, page_token))
        result = self.search[query.query_id, page_token]
        if isinstance(result, BaseException):
            raise result
        return result

    def fetch_comment_threads(self, video_id, page_token=None):
        report = self._check_report()
        assert any(op.video_id == video_id for op in report.operations)
        hits = json.loads(report.files["search_hits"].read_text())
        assert any(hit["video_id"] == video_id for hit in hits)
        self.calls.append(("parents", video_id, page_token))
        result = self.parents[video_id, page_token]
        if isinstance(result, BaseException):
            raise result
        return result

    def fetch_replies(self, video_id, parent_id, page_token=None):
        self._check_report()
        self.calls.append(("replies", parent_id, page_token))
        result = self.replies[parent_id, page_token]
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def queries():
    return (
        SearchQuery(query_id="ru", language_hint="ru", text="тест"),
        SearchQuery(query_id="en", language_hint="en", text="test"),
    )


def assert_saved(report):
    assert RunReport.model_validate_json(report.files["report"].read_text()) == report
    assert report.finished_at is not None
    exported = json.loads(report.files["comments"].read_text())
    assert exported == [
        item.model_dump(mode="json")
        for item in iter_comments(report.files["comments_journal"])
    ]


def test_common_video_has_one_journal_and_two_search_links(tmp_path, queries):
    client = Client(
        tmp_path,
        {
            (query.query_id, None): Page(
                items=(video("shared"),), next_page_token="unused"
            )
            for query in queries
        },
        {("shared", None): Page(items=(parent("shared", 1),))},
        {("p-shared", None): Page(items=(comment("reply", "shared", "p-shared"),))},
    )
    report = run_search_collection(
        client,
        queries,
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=1),
    )
    assert report.status == RunStatus.COMPLETED
    assert len(list(tmp_path.iterdir())) == 1
    assert report.counters.requests == RequestCounts(
        search=2, top_level_comments=1, replies=1
    )
    assert report.counters.videos_found == report.counters.videos_processed == 1
    assert report.counters.top_level_comments == report.counters.replies == 1
    assert len(json.loads(report.files["videos"].read_text())) == 1
    assert len(json.loads(report.files["search_hits"].read_text())) == 2
    assert [result.usable_video_ids for result in report.search_results] == [
        ("shared",),
        ("shared",),
    ]
    assert all(result.shortfall == 0 for result in report.search_results)
    assert_saved(report)


def test_dobor_preserves_partial_video_and_accumulates_counts(tmp_path, queries):
    client = Client(
        tmp_path,
        {
            ("ru", None): Page(
                items=(video("disabled"), video("partial")), next_page_token="next"
            ),
            ("ru", "next"): Page(items=(video("good"),)),
        },
        {
            ("disabled", None): VideoUnavailableError(
                "disabled", reason="commentsDisabled"
            ),
            ("partial", None): Page(items=(parent("partial"),), next_page_token="fail"),
            ("partial", "fail"): ApiError("failed", reason="httpError"),
            ("good", None): Page(items=(parent("good"),)),
        },
    )
    report = run_search_collection(
        client,
        queries[:1],
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=1),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.requests == RequestCounts(search=2, top_level_comments=4)
    assert report.counters.videos_found == report.counters.videos_processed == 3
    assert report.counters.top_level_comments == 2
    assert report.counters.item_counts.received_items == 2
    assert report.search_results[0].usable_video_ids == ("good",)
    assert [decision.reason for decision in report.candidates] == [
        "commentsDisabled",
        "incompleteComments",
        "usable",
    ]
    assert [
        item.video_id for item in iter_comments(report.files["comments_journal"])
    ] == ["partial", "good"]
    assert_saved(report)


def test_interrupt_on_second_video_keeps_both_videos_and_correct_branch_counts(
    tmp_path, queries
):
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"), video("two")))},
        {
            ("one", None): Page(items=(parent("one", 1),)),
            ("two", None): Page(items=(parent("two", 1),)),
        },
        {
            ("p-one", None): Page(items=(comment("r-one", "one", "p-one"),)),
            ("p-two", None): Page(
                items=(comment("r-two", "two", "p-two"),), next_page_token="cancel"
            ),
            ("p-two", "cancel"): KeyboardInterrupt(),
        },
    )
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.top_level_comments == report.counters.replies == 2
    assert report.counters.item_counts.saved_comments == 4
    branches = [op for op in report.operations if op.operation == Operation.REPLIES]
    assert [branch.collected for branch in branches] == [1, 1]
    assert branches[-1].stop_reason == StopReason.INTERRUPTED
    parents = [
        op for op in report.operations if op.operation == Operation.TOP_LEVEL_COMMENTS
    ]
    assert [op.collected for op in parents] == [1, 1]
    assert report.search_results[0].usable_video_ids == ("one",)
    assert report.search_results[0].stop_reason == StopReason.INTERRUPTED
    assert report.counters.requests == RequestCounts(
        search=1, top_level_comments=2, replies=3
    )
    assert not report.errors
    assert_saved(report)


def test_interrupt_during_search_preserves_previous_video(tmp_path, queries):
    client = Client(
        tmp_path,
        {
            ("ru", None): Page(items=(video("one"),), next_page_token="cancel"),
            ("ru", "cancel"): KeyboardInterrupt(),
        },
        {("one", None): Page(items=(parent("one"),))},
    )
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.requests == RequestCounts(search=2, top_level_comments=1)
    assert report.counters.top_level_comments == 1
    assert not report.errors
    assert_saved(report)


def test_search_quota_collects_buffer_without_further_search_requests(
    tmp_path, queries
):
    client = Client(
        tmp_path,
        {
            ("ru", None): Page(items=(video("ru1"),), next_page_token="quota"),
            ("en", None): Page(
                items=(video("en1"), video("en2")), next_page_token="unused"
            ),
            ("ru", "quota"): QuotaExceededError("quota", reason="quotaExceeded"),
        },
        {(name, None): Page(items=(parent(name),)) for name in ("ru1", "en1", "en2")},
    )
    report = run_search_collection(
        client, queries, CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.top_level_comments == 3
    assert report.counters.requests == RequestCounts(search=3, top_level_comments=3)
    assert all(
        result.stop_reason == StopReason.QUOTA_EXCEEDED
        for result in report.search_results
    )
    assert report.errors[-1].operation == Operation.SEARCH
    assert_saved(report)


def test_export_failure_keeps_journal_and_report(tmp_path, queries, monkeypatch):
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"),))},
        {("one", None): Page(items=(parent("one"),))},
    )

    def fail(self):
        raise StorageError("export failed")

    monkeypatch.setattr(RunStorage, "export_json", fail)
    report = run_search_collection(
        client,
        queries[:1],
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=1),
    )
    assert report.status == RunStatus.PARTIAL
    assert list(iter_comments(report.files["comments_journal"]))
    assert report.errors[-1].reason == "exportFailed"
    assert RunReport.model_validate_json(report.files["report"].read_text()) == report


def test_actual_attempt_counts_survive_nested_video_collection(tmp_path, queries):
    class CountingClient(Client):
        counts = RequestCounts()

        @property
        def request_counts(self):
            return self.counts

        def search_videos(self, *args, **kwargs):
            self.counts = self.counts.model_copy(
                update={"search": self.counts.search + 2}
            )
            return super().search_videos(*args, **kwargs)

        def fetch_comment_threads(self, *args, **kwargs):
            self.counts = self.counts.model_copy(
                update={"top_level_comments": self.counts.top_level_comments + 3}
            )
            return super().fetch_comment_threads(*args, **kwargs)

    client = CountingClient(
        tmp_path,
        {("ru", None): Page(items=(video("one"), video("two")))},
        {(name, None): Page(items=(parent(name),)) for name in ("one", "two")},
    )
    report = run_search_collection(
        client,
        queries[:1],
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=2),
    )
    assert report.counters.requests == RequestCounts(search=2, top_level_comments=6)
    assert_saved(report)


def test_storage_failure_after_second_page_write_preserves_counts(
    tmp_path, queries, monkeypatch
):
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"), video("two")))},
        {(name, None): Page(items=(parent(name),)) for name in ("one", "two")},
    )
    original = RunStorage.append_comments

    def fail_after_write(self, records):
        original(self, records)
        if records and records[0].video_id == "two":
            raise StorageError("write failed")

    monkeypatch.setattr(RunStorage, "append_comments", fail_after_write)
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.top_level_comments == 2
    assert report.counters.item_counts.saved_comments == 2
    assert report.counters.requests == RequestCounts(search=1, top_level_comments=2)
    parents = [
        op for op in report.operations if op.operation == Operation.TOP_LEVEL_COMMENTS
    ]
    assert [op.collected for op in parents] == [1, 1]
    assert parents[-1].stop_reason == StopReason.ERROR
    assert report.errors[-1].operation == Operation.STORAGE
    assert report.errors[-1].video_id == "two"
    assert_saved(report)


def test_metadata_failure_keeps_previous_json_and_stops_before_comments(
    tmp_path, queries, monkeypatch
):
    client = Client(tmp_path, {("ru", None): Page(items=(video("one"),))}, {})
    original = Path.replace
    writes = 0

    def fail_second_hit_write(self, target):
        nonlocal writes
        if target.name == "search_hits.json":
            writes += 1
            if writes == 2:
                raise OSError("secret-key")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", fail_second_hit_write)
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.PARTIAL
    assert client.calls == [("search", "ru", None)]
    assert json.loads(report.files["search_hits"].read_text()) == []
    assert not list(report.files["report"].parent.glob(".*.tmp"))
    assert "secret-key" not in report.model_dump_json()
    assert report.errors[-1].operation == Operation.STORAGE
    assert_saved(report)


def test_interrupt_during_metadata_write_finishes_both_files(
    tmp_path, queries, monkeypatch
):
    client = Client(tmp_path, {("ru", None): Page(items=(video("one"),))}, {})
    original = Path.replace
    writes = 0

    def interrupt_second_video_write(self, target):
        nonlocal writes
        result = original(self, target)
        if target.name == "videos.json":
            writes += 1
            if writes == 2:
                signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(Path, "replace", interrupt_second_video_write)
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert client.calls == [("search", "ru", None)]
    assert len(json.loads(report.files["videos"].read_text())) == 1
    assert len(json.loads(report.files["search_hits"].read_text())) == 1
    assert report.counters.videos_found == 1
    assert report.operations[0].collected == 1
    assert_saved(report)


def test_initial_checkpoint_failure_is_reported_without_index_error(
    tmp_path, queries, monkeypatch
):
    client = Client(tmp_path, {}, {})
    original = RunStorage.write_report
    writes = 0

    def fail_second_report(self, report):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise StorageError("report failed")
        original(self, report)

    monkeypatch.setattr(RunStorage, "write_report", fail_second_report)
    report = run_search_collection(
        client, queries, CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.FAILED
    assert not client.calls
    assert len(report.operations) == 2
    assert all(op.stop_reason == StopReason.ERROR for op in report.operations)
    assert_saved(report)


def test_search_error_survives_later_interruption(tmp_path, queries):
    client = Client(
        tmp_path,
        {
            ("ru", None): ApiError("failed", reason="httpError"),
            ("en", None): Page(items=(video("one"),)),
        },
        {("one", None): KeyboardInterrupt()},
    )
    report = run_search_collection(
        client, queries, CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert len(report.errors) == 1
    assert report.errors[0].operation == Operation.SEARCH
    assert report.errors[0].query_id == "ru"
    assert report.search_results[0].stop_reason == StopReason.ERROR
    assert report.search_results[1].stop_reason == StopReason.INTERRUPTED
    assert_saved(report)


def test_exhausted_search_stays_exhausted_when_other_search_is_interrupted(
    tmp_path, queries
):
    client = Client(
        tmp_path, {("ru", None): Page(), ("en", None): KeyboardInterrupt()}, {}
    )
    report = run_search_collection(
        client, queries, CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert report.search_results[0].stop_reason == StopReason.EXHAUSTED
    assert report.search_results[1].stop_reason == StopReason.INTERRUPTED
    assert_saved(report)


def test_export_failure_does_not_replace_interrupted_status(
    tmp_path, queries, monkeypatch
):
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"),))},
        {("one", None): KeyboardInterrupt()},
    )

    def fail(self):
        raise StorageError("export failed")

    monkeypatch.setattr(RunStorage, "export_json", fail)
    report = run_search_collection(
        client, queries[:1], CollectionSettings(output_dir=tmp_path)
    )
    assert report.status == RunStatus.INTERRUPTED
    assert any(error.reason == "exportFailed" for error in report.errors)
    assert RunReport.model_validate_json(report.files["report"].read_text()) == report


@pytest.mark.parametrize(
    "target,expected", [(None, RunStatus.COMPLETED), (3, RunStatus.PARTIAL)]
)
def test_all_and_shortfall_are_saved_in_report(tmp_path, queries, target, expected):
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"),))},
        {("one", None): Page(items=(parent("one"),))},
    )
    report = run_search_collection(
        client,
        queries[:1],
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=target),
    )
    assert report.status == expected
    assert report.search_results[0].target == target
    assert report.search_results[0].shortfall == (None if target is None else 2)
    assert report.search_results[0].stop_reason == StopReason.EXHAUSTED
    assert_saved(report)


def test_data_errors_accumulate_without_disqualifying_valid_parents(tmp_path, queries):
    invalid = InvalidRecord(
        operation=Operation.TOP_LEVEL_COMMENTS,
        video_id="one",
        collected_at=datetime(2026, 11, 11, tzinfo=UTC),
        item_index=1,
        issues=(RecordIssue(field="textDisplay", code="missing"),),
    )
    client = Client(
        tmp_path,
        {("ru", None): Page(items=(video("one"), video("two")))},
        {
            ("one", None): Page(items=(parent("one"),), invalid_records=(invalid,)),
            ("two", None): Page(items=(parent("two"),)),
        },
    )
    report = run_search_collection(
        client,
        queries[:1],
        CollectionSettings(output_dir=tmp_path, max_videos_per_language=2),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.data_errors is True
    assert report.counters.item_counts.received_items == 3
    assert report.counters.item_counts.saved_comments == 2
    assert report.counters.item_counts.invalid_records == 1
    assert report.search_results[0].usable_video_ids == ("one", "two")
    assert len(report.files["invalid_records"].read_text().splitlines()) == 1
    assert_saved(report)
