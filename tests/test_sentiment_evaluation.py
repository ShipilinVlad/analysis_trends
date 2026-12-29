import json

import pytest
from test_sentiment_pipeline import TIMESTAMP, FakeAnalyzer
from test_source_adapters import MemorySource

from youtube_analytics import cli
from youtube_analytics.analysis import (
    EvaluationError,
    EvaluationReport,
    analyze_sentiment,
    compute_metrics,
    evaluate_sentiment,
    parse_label_mapping,
)
from youtube_analytics.analysis import labels as labels_module
from youtube_analytics.preprocessing import SourceRecord, process_source


def labeled(identifier, text, label):
    return SourceRecord(
        record_id=identifier,
        group_id="dataset",
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
        label=label,
    )


GOOD = "Спасибо автору, очень полезное и интересное видео"
BAD = "Это очень плохо, ужасное и скучное видео без смысла"
ENGLISH_BAD = "This is bad, I really did not like this video at all"


@pytest.fixture
def sentiment_report(tmp_path):
    records = [
        labeled("1", GOOD, "positive"),
        labeled("2", BAD, "negative"),
        labeled("3", GOOD + " снова", "negative"),
        labeled("4", BAD + " снова", "neautral"),
        labeled("5", ENGLISH_BAD, "NEG"),
        labeled("6", GOOD + " ещё", "skip"),
        labeled("7", GOOD + " опять", None),
        labeled("8", GOOD + " вновь", "5"),
        labeled("9", GOOD + " тоже", "5"),
    ]
    prepared = process_source(MemorySource(tmp_path, records, "csv"))
    report = analyze_sentiment(prepared.files["report"], analyzer=FakeAnalyzer())
    return report.files["report"]


def test_metrics_match_manual_calculation():
    pairs = [
        ("positive", "positive"),
        ("positive", "negative"),
        ("negative", "negative"),
        ("neutral", "negative"),
    ]

    metrics = compute_metrics(pairs)

    assert metrics.support == 4
    assert metrics.accuracy == 0.5
    assert metrics.confusion["neutral"]["negative"] == 1
    negative = metrics.classes["negative"]
    assert (negative.precision, negative.recall, negative.f1) == (0.3333, 1.0, 0.5)
    positive = metrics.classes["positive"]
    assert (positive.precision, positive.recall) == (1.0, 0.5)
    assert positive.f1 == 0.6667
    assert metrics.classes["neutral"].f1 == 0
    assert metrics.macro_f1 == round((0.5 + 0.6667 + 0) / 3, 4)


def test_macro_f1_ignores_classes_absent_everywhere():
    metrics = compute_metrics([("positive", "positive"), ("negative", "negative")])

    assert metrics.macro_f1 == 1.0
    assert metrics.classes["neutral"].support == 0


def test_metrics_need_examples():
    with pytest.raises(ValueError):
        compute_metrics([])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", {}),
        (
            "0=negative, 1=neutral,2=positive",
            {"0": "negative", "1": "neutral", "2": "positive"},
        ),
        ("Bad=neg,good=позитив", {"bad": "negative", "good": "positive"}),
    ],
)
def test_label_mapping_is_parsed(value, expected):
    assert parse_label_mapping(value) == expected


@pytest.mark.parametrize("value", ["0", "0=great", "=negative", "0:negative"])
def test_invalid_label_mapping_is_rejected(value):
    with pytest.raises(EvaluationError):
        parse_label_mapping(value)


def test_evaluation_counts_labels_and_saves_report(sentiment_report):
    report = evaluate_sentiment(sentiment_report)

    counters = report.counters
    assert (counters.records, counters.evaluated) == (9, 5)
    assert (counters.unlabeled, counters.skipped, counters.unmapped) == (1, 1, 2)
    assert counters.unmapped_labels == {"5": 2}
    assert report.overall.support == 5
    assert report.overall.accuracy == 0.6
    assert report.overall.confusion["negative"] == {
        "negative": 2,
        "neutral": 0,
        "positive": 1,
    }
    assert report.overall.confusion["neutral"]["negative"] == 1
    assert set(report.groups) == {"ru", "en"}
    assert report.groups["en"].support == 1
    saved = sentiment_report.parent / f"{report.evaluation_id}.json"
    assert EvaluationReport.model_validate_json(saved.read_text()) == report
    assert not list(sentiment_report.parent.glob(".*.tmp"))


def test_custom_mapping_adds_numeric_labels(sentiment_report):
    report = evaluate_sentiment(sentiment_report, {"5": "positive"})

    assert report.counters.evaluated == 7
    assert report.counters.unmapped == 0
    assert report.label_mapping == {"5": "positive"}


def test_unlabeled_analysis_has_no_metrics(tmp_path):
    prepared = process_source(
        MemorySource(
            tmp_path, [labeled("1", GOOD, None), labeled("2", BAD, None)], "csv"
        )
    )
    sentiment = analyze_sentiment(prepared.files["report"], analyzer=FakeAnalyzer())

    report = evaluate_sentiment(sentiment.files["report"])

    assert report.overall is None
    assert report.groups == {}
    assert report.counters.unlabeled == 2


def test_broken_inputs_are_reported(sentiment_report, tmp_path):
    with pytest.raises(EvaluationError):
        evaluate_sentiment(tmp_path / "missing.json")
    journal = sentiment_report.parent / "sentiment.jsonl"
    journal.write_text(journal.read_text() + json.dumps({"broken": True}) + "\n")
    with pytest.raises(EvaluationError, match="Строка: 10"):
        evaluate_sentiment(sentiment_report)


def test_console_evaluation(sentiment_report, monkeypatch, capsys):
    answers = iter(
        [
            "evaluate-sentiment",
            str(sentiment_report),
            "5",
            "5=positive",
            "",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(sentiment_report.parent / "settings.json")

    output = capsys.readouterr().out
    assert "Сопоставление меток пишется так" in output
    assert "Записей: 9, оценено: 7" in output
    assert "Всего: accuracy" in output
    assert "Матрица ошибок" in output
    assert "evaluation:" in output


class Entry:
    def __init__(self, label, annotator):
        self.label = label
        self.annotator = annotator


def test_store_labels_replace_dataset_labels(sentiment_report):
    labels = {
        "1": Entry("positive", "user"),
        "2": Entry("positive", "claude"),
        "3": Entry("skip", "user"),
        "5": Entry("negative", "adjudicated"),
    }

    report = evaluate_sentiment(sentiment_report, labels=labels)

    assert report.label_source == "store"
    assert report.annotators is None
    counters = report.counters
    assert (counters.evaluated, counters.skipped, counters.unlabeled) == (3, 1, 5)
    assert report.overall.accuracy == round(2 / 3, 4)


def test_store_labels_can_be_limited_to_annotators(sentiment_report):
    labels = {
        "1": Entry("positive", "user"),
        "2": Entry("positive", "claude"),
        "5": Entry("negative", "adjudicated"),
    }

    report = evaluate_sentiment(
        sentiment_report, labels=labels, annotators=["user", "adjudicated", "user"]
    )

    assert report.annotators == ("adjudicated", "user")
    assert report.counters.evaluated == 2
    assert report.overall.accuracy == 1.0
    saved = sentiment_report.parent / f"{report.evaluation_id}.json"
    assert EvaluationReport.model_validate_json(saved.read_text()) == report


def test_console_evaluation_with_store(sentiment_report, monkeypatch, capsys):
    store = sentiment_report.parent / "labels.csv"
    store.write_text(
        "comment_id,label,annotator,language,labeled_at\n"
        "1,positive,user,ru,2026-12-01T00:00:00+00:00\n"
        "2,positive,claude,ru,2026-12-01T00:00:00+00:00\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(labels_module, "LABELS_PATH", store)
    answers = iter(
        ["evaluate-sentiment", str(sentiment_report), "", "labels", "user", "exit"]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(sentiment_report.parent / "settings.json")

    output = capsys.readouterr().out
    assert "Метки: хранилище разметки, разметчики: user." in output
    assert "оценено: 1" in output
