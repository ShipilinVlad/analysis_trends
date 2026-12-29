from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    ItemCounts,
    RunCounters,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import (
    PreparedComment,
    PreprocessingCounters,
    PreprocessingIssue,
    PreprocessingReport,
    PreprocessingSettings,
    PreprocessingSource,
    prepare_comment,
    records,
)

SOURCE_STARTED = datetime(2026, 1, 1, tzinfo=UTC)
PROCESS_STARTED = datetime(2026, 11, 11, tzinfo=UTC)


def source_report(status=RunStatus.COMPLETED):
    return RunReport(
        run_id="source-run",
        started_at=SOURCE_STARTED,
        finished_at=SOURCE_STARTED + timedelta(hours=1),
        status=status,
        settings=CollectionSettings(),
        counters=RunCounters(
            top_level_comments=2,
            item_counts=ItemCounts(received_items=2, saved_comments=2),
        ),
    )


def source_snapshot(status=RunStatus.COMPLETED):
    return PreprocessingSource.from_report(
        source_report(status), Path("source/report.json"), Path("source/comments.jsonl")
    )


def report(**updates):
    settings = PreprocessingSettings()
    source = source_snapshot()
    payload = {
        "processing_id": "preprocessing-run",
        "source": source,
        "settings": settings,
        "config_hash": settings.config_hash,
        "started_at": PROCESS_STARTED,
        "retention": source.effective_retention,
    } | updates
    return PreprocessingReport(**payload)


def comment(text="private@example.com"):
    return CommentRecord(
        comment_id="comment",
        video_id="video",
        text=text,
        published_at=SOURCE_STARTED,
        updated_at=SOURCE_STARTED,
        collected_at=SOURCE_STARTED,
    )


def test_rule_error_retains_identity_without_exception_text_or_partial_result(
    monkeypatch,
):
    monkeypatch.setattr(
        records,
        "prepare_text",
        Mock(
            side_effect=[
                ValueError("private@example.com secret-key"),
                records.prepare_text("Следующий"),
            ]
        ),
    )
    source = comment()
    original = source.model_dump_json()
    failed = prepare_comment(source, "source-run")
    following = prepare_comment(comment("Следующий"), "source-run")
    assert failed.status == "processing_error"
    assert failed.error_code == "rule_processing_failed"
    assert failed.comment_id == source.comment_id
    assert failed.source_updated_at == source.updated_at
    assert failed.masked_text is failed.features is None
    assert failed.topic_decision == failed.sentiment_decision == "processing_error"
    assert failed.topic_exclusion_reason is failed.sentiment_exclusion_reason is None
    assert failed.language_status == failed.spam_status == "not_evaluated"
    assert failed.privacy_status == "not_evaluated"
    assert "private@example.com" not in failed.model_dump_json()
    assert "secret-key" not in failed.model_dump_json()
    assert following.status == "prepared"
    assert following.masked_text == "Следующий"
    assert source.model_dump_json() == original
    assert PreparedComment.model_validate_json(failed.model_dump_json()) == failed


@pytest.mark.parametrize(
    "failure",
    [KeyboardInterrupt(), SystemExit(), MemoryError(), RecursionError(), OSError()],
)
def test_cancellation_and_resource_errors_are_not_masked_as_record_errors(
    monkeypatch, failure
):
    monkeypatch.setattr(records, "prepare_text", Mock(side_effect=failure))
    with pytest.raises(type(failure)):
        prepare_comment(comment(), "source-run")


@pytest.mark.parametrize(
    "updates",
    [
        {"masked_text": "partial"},
        {"error_code": None},
        {"privacy_status": "rules_only_unverified"},
        {"quality_flags": ("empty_text",)},
        {"topic_decision": "excluded", "exclusion_reason": "empty_text"},
        {"raw_error": "private"},
    ],
)
def test_error_record_cannot_be_misrepresented_as_empty_or_processed(
    monkeypatch, updates
):
    monkeypatch.setattr(
        records, "prepare_text", Mock(side_effect=ValueError("private"))
    )
    failed = prepare_comment(comment(), "source-run")
    with pytest.raises(ValidationError):
        PreparedComment.model_validate(failed.model_dump() | updates)


@pytest.mark.parametrize("with_retention", [False, True])
def test_source_snapshot_uses_explicit_paths_and_retains_source_metadata(
    with_retention,
):
    original = source_report()
    if with_retention:
        original = original.model_copy(
            update={"retention": source_snapshot().effective_retention}
        )
    payload = original.model_dump_json()
    source = PreprocessingSource.from_report(
        original, Path("chosen/report.json"), Path("chosen/comments.jsonl")
    )
    assert source.report_path == Path("chosen/report.json")
    assert source.comments_path == Path("chosen/comments.jsonl")
    assert source.run_id == original.run_id
    assert source.status == original.status
    assert source.saved_comments == 2
    assert source.retention == original.retention
    assert source.effective_retention.review_due_at == datetime(2026, 1, 31, tzinfo=UTC)
    assert original.model_dump_json() == payload


def test_completed_report_round_trip_and_retention_stays_with_old_source():
    prepared = report(
        status=RunStatus.COMPLETED,
        input_complete=True,
        finished_at=PROCESS_STARTED + timedelta(seconds=1),
        counters=PreprocessingCounters(
            input_records=2,
            output_records=2,
            prepared_records=2,
            excluded_records=1,
            topic_included=1,
            sentiment_included=1,
            topic_exclusions={"empty_text": 1},
            sentiment_exclusions={"empty_text": 1},
            language_counts={"ru": 1},
            flag_counts={"empty_text": 1},
        ),
        files={"prepared_comments": Path("prepared_comments.jsonl")},
    )
    assert (
        PreprocessingReport.model_validate_json(prepared.model_dump_json()) == prepared
    )
    assert prepared.retention.review_due_at < prepared.started_at
    assert prepared.retention == prepared.source.effective_retention
    assert prepared.config_hash == prepared.settings.config_hash


def test_partial_source_remains_visible_even_when_all_saved_records_are_processed():
    prepared = report(
        source=source_snapshot(RunStatus.PARTIAL),
        status=RunStatus.PARTIAL,
        finished_at=PROCESS_STARTED,
        input_complete=True,
        counters=PreprocessingCounters(
            input_records=2,
            output_records=2,
            prepared_records=2,
            topic_included=2,
            sentiment_included=2,
        ),
    )
    assert prepared.source.status == RunStatus.PARTIAL
    assert prepared.input_complete
    with pytest.raises(ValidationError):
        PreprocessingReport.model_validate(
            prepared.model_dump() | {"status": RunStatus.COMPLETED}
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"input_records": 2, "output_records": 1, "prepared_records": 1},
        {"input_records": 1, "output_records": 1},
        {
            "input_records": 1,
            "output_records": 1,
            "prepared_records": 1,
            "topic_included": 1,
        },
        {
            "input_records": 1,
            "output_records": 1,
            "prepared_records": 1,
            "topic_included": 1,
            "sentiment_exclusions": {"too_short_for_topics": 1},
        },
        {
            "input_records": 1,
            "output_records": 1,
            "prepared_records": 1,
            "topic_included": 1,
            "sentiment_exclusions": {"emoji_only": 1},
        },
        {"language_counts": {"ru": 1}},
        {"topic_exclusions": {"spam": 1}},
        {"excluded_records": 1},
        {"duplicate_text_records": 1},
        {"duplicate_text_groups": 1},
        {"replies_with_parent": 1},
        {"flag_counts": {"empty_text": 1}},
        {"processing_errors": True},
    ],
)
def test_counter_contract_rejects_lost_or_double_counted_records(changes):
    with pytest.raises(ValidationError):
        PreprocessingCounters(**changes)


def test_counters_separate_duplicate_ids_text_groups_errors_and_empty_text():
    counters = PreprocessingCounters(
        input_records=5,
        output_records=4,
        prepared_records=3,
        processing_errors=1,
        duplicate_ids=1,
        excluded_records=1,
        duplicate_text_groups=1,
        duplicate_text_records=2,
        replies_with_parent=1,
        replies_without_parent=1,
        topic_included=1,
        sentiment_included=2,
        topic_exclusions={"empty_text": 1, "too_short_for_topics": 1},
        sentiment_exclusions={"empty_text": 1},
        flag_counts={"empty_text": 1, "has_url": 2},
    )
    assert counters.input_records == counters.output_records + counters.duplicate_ids
    assert (
        counters.prepared_records + counters.processing_errors
        == counters.output_records
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"config_hash": "0" * 64},
        {"finished_at": PROCESS_STARTED},
        {"status": RunStatus.PARTIAL},
        {"status": RunStatus.COMPLETED, "finished_at": PROCESS_STARTED},
        {"input_complete": True},
        {"schema_version": True},
    ],
)
def test_report_rejects_misleading_lifecycle_and_configuration(updates):
    with pytest.raises(ValidationError):
        report(**updates)


def test_report_cannot_extend_retention_to_processing_date():
    source = source_snapshot()
    changed = source.effective_retention.model_copy(
        update={
            "data_refreshed_at": PROCESS_STARTED,
            "review_due_at": PROCESS_STARTED + timedelta(days=30),
        }
    )
    with pytest.raises(ValidationError, match="срок хранения"):
        report(retention=changed)


def test_processing_errors_cannot_be_hidden_by_completed_status():
    counters = PreprocessingCounters(
        input_records=2,
        output_records=2,
        prepared_records=1,
        processing_errors=1,
        topic_included=1,
        sentiment_included=1,
    )
    with pytest.raises(ValidationError, match="completed"):
        report(
            status=RunStatus.COMPLETED,
            finished_at=PROCESS_STARTED,
            input_complete=True,
            counters=counters,
        )


def test_lifecycle_diagnostics_accept_only_safe_codes_and_positions():
    issue = PreprocessingIssue(
        stage="source", code="invalid_source_record", line_number=3
    )
    prepared = report(
        status=RunStatus.PARTIAL, finished_at=PROCESS_STARTED, errors=(issue,)
    )
    assert prepared.errors[0].line_number == 3
    with pytest.raises(ValidationError):
        PreprocessingIssue(stage="source", code="private error message")
    with pytest.raises(ValidationError):
        PreprocessingIssue(stage="source", code="invalid_source_record", line_number=0)
