from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from youtube_analytics.analysis import (
    NO_LANGUAGE_GROUP,
    SENTIMENT_LABELS,
    NeutralSentimentAnalyzer,
    SentimentAnalyzer,
    SentimentCounters,
    SentimentIssue,
    SentimentPrediction,
    SentimentRecord,
    SentimentReport,
    SentimentScores,
    SentimentSource,
    adapters,
    comment_scope,
    create_sentiment_analyzer,
    language_group,
    register_sentiment_analyzer,
    sentiment_analyzers,
)
from youtube_analytics.errors import ParserError
from youtube_analytics.models import RetentionInfo, RunStatus

STARTED = datetime(2026, 11, 11, tzinfo=UTC)
RETENTION = RetentionInfo(
    data_refreshed_at=STARTED, review_due_at=STARTED + timedelta(days=30)
)


def scores(negative=0.1, neutral=0.2, positive=0.7):
    return SentimentScores(negative=negative, neutral=neutral, positive=positive)


def source(source_type="youtube", status=RunStatus.COMPLETED):
    return SentimentSource(
        preprocessing_report=Path("preprocessing_report.json"),
        prepared_comments=Path("prepared_comments.jsonl"),
        processing_id="prep_1",
        source_run_id="run_1",
        source_type=source_type,
        preprocessing_status=status,
    )


def report(**changes):
    values = {
        "analysis_id": "sent_1",
        "source": source(),
        "adapter_id": "none",
        "model_id": "none",
        "started_at": STARTED,
        "retention": RETENTION,
    } | changes
    return SentimentReport(**values)


def test_labels_are_fixed_three_classes():
    assert SENTIMENT_LABELS == ("negative", "neutral", "positive")


def test_scores_from_model_values_and_best_label():
    result = SentimentScores.from_values([0.05, 0.15, 0.8])

    assert result.best == "positive"
    assert SentimentPrediction.from_scores(result).label == "positive"


@pytest.mark.parametrize(
    "values",
    [
        {"negative": 0.5, "neutral": 0.5, "positive": 0.5},
        {"negative": -0.1, "neutral": 0.6, "positive": 0.5},
        {"negative": float("nan"), "neutral": 0.5, "positive": 0.5},
        {"negative": 0.5, "neutral": 0.5},
    ],
)
def test_invalid_distributions_are_rejected(values):
    with pytest.raises(ValidationError):
        SentimentScores.model_validate(values)


def test_from_values_requires_three_classes():
    with pytest.raises(ValueError):
        SentimentScores.from_values([0.5, 0.5])


def test_prediction_label_must_be_most_likely():
    with pytest.raises(ValidationError):
        SentimentPrediction(label="negative", scores=scores())


def test_stub_is_registered_and_returns_neutral():
    analyzer = create_sentiment_analyzer("none")

    assert isinstance(analyzer, SentimentAnalyzer)
    assert isinstance(analyzer, NeutralSentimentAnalyzer)
    assert "none" in sentiment_analyzers()
    predictions = analyzer.predict(["Хорошо", "❤"], ["ru", None])
    assert [prediction.label for prediction in predictions] == ["neutral"] * 2
    with pytest.raises(ValueError):
        analyzer.predict(["a"], [])


def test_registry_rejects_unknown_and_duplicate(monkeypatch):
    monkeypatch.setattr(adapters, "_ANALYZERS", {})
    register_sentiment_analyzer("fake")(NeutralSentimentAnalyzer)

    assert create_sentiment_analyzer("fake", device="cpu").model_id == "none"
    with pytest.raises(ValueError):
        register_sentiment_analyzer("fake")(NeutralSentimentAnalyzer)
    with pytest.raises(ParserError, match="Неизвестная модель"):
        create_sentiment_analyzer("missing")


@pytest.mark.parametrize(
    ("parent_id", "mention", "expected"),
    [(None, False, "video"), (None, True, "mention"), ("p", True, "reply")],
)
def test_comment_scope_separates_replies_and_mentions(parent_id, mention, expected):
    assert comment_scope(parent_id, mention) == expected


def test_emoji_records_form_separate_group():
    assert language_group("ru") == "ru"
    assert language_group(None) == NO_LANGUAGE_GROUP == "emoji"


def test_record_round_trip_and_label_check():
    record = SentimentRecord(
        source_type="youtube",
        source_run_id="run",
        processing_id="prep",
        comment_id="c",
        video_id="v",
        published_at=STARTED,
        language=None,
        scope="video",
        label="positive",
        scores=scores(),
        model_id="model",
    )

    assert SentimentRecord.model_validate_json(record.model_dump_json()) == record
    with pytest.raises(ValidationError):
        SentimentRecord.model_validate(record.model_dump() | {"label": "neutral"})
    with pytest.raises(ValidationError):
        SentimentRecord.model_validate(record.model_dump() | {"text": "private"})
    with pytest.raises(ValidationError):
        SentimentRecord.model_validate(record.model_dump() | {"scope": "reply"})
    with pytest.raises(ValidationError):
        SentimentRecord.model_validate(record.model_dump() | {"parent_id": "p"})
    assert SentimentRecord.model_validate(
        record.model_dump() | {"parent_id": "p", "scope": "reply"}
    )


@pytest.mark.parametrize(
    "values",
    [
        {"input_records": 2, "eligible_records": 1},
        {"input_records": 1, "eligible_records": 1, "analyzed_records": 2},
        {"input_records": 1, "eligible_records": 1, "analyzed_records": 1},
        {"label_counts": {"ru": {"positive": 1}}},
        {"label_counts": {"ru": {"good": 0}}},
        {"input_records": 2, "eligible_records": 1, "unsupported_records": 2},
        {"scope_counts": {"video": {"positive": 1}}},
        {"scope_counts": {"thread": {"positive": 0}}},
    ],
)
def test_inconsistent_counters_are_rejected(values):
    with pytest.raises(ValidationError):
        SentimentCounters(**values)


def test_unsupported_records_complete_the_input_count():
    counters = SentimentCounters(
        input_records=3, eligible_records=1, skipped_records=1, unsupported_records=1
    )

    assert counters.unsupported_records == 1


def test_counters_group_labels_by_language():
    counters = SentimentCounters(
        input_records=4,
        eligible_records=3,
        skipped_records=1,
        analyzed_records=3,
        label_counts={"ru": {"positive": 2}, "emoji": {"positive": 1}},
        scope_counts={"video": {"positive": 2}, "reply": {"positive": 1}},
    )

    assert counters.label_counts["emoji"]["positive"] == 1


def test_completed_report_requires_full_clean_analysis():
    counters = SentimentCounters(
        input_records=1,
        eligible_records=1,
        analyzed_records=1,
        label_counts={"ru": {"neutral": 1}},
        scope_counts={"video": {"neutral": 1}},
    )
    finished = {"status": RunStatus.COMPLETED, "finished_at": STARTED}

    done = report(input_complete=True, counters=counters, **finished)

    assert SentimentReport.model_validate_json(done.model_dump_json()) == done
    with pytest.raises(ValidationError):
        report(input_complete=False, counters=counters, **finished)
    with pytest.raises(ValidationError):
        report(
            input_complete=True,
            counters=counters,
            errors=(SentimentIssue(stage="model", code="model_failed"),),
            **finished,
        )
    with pytest.raises(ValidationError):
        report(
            input_complete=True,
            counters=counters,
            source=source(status=RunStatus.PARTIAL),
            **finished,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"retention": None},
        {"source": source("csv")},
        {"finished_at": STARTED},
        {"status": RunStatus.PARTIAL},
        {"status": RunStatus.PARTIAL, "finished_at": STARTED - timedelta(seconds=1)},
    ],
)
def test_report_rejects_inconsistent_metadata(changes):
    with pytest.raises(ValidationError):
        report(**changes)


def test_dataset_report_has_no_retention():
    assert report(source=source("csv"), retention=None).retention is None
