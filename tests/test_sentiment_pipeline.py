from datetime import UTC, datetime

import pytest
from test_source_adapters import MemorySource

from youtube_analytics import cli
from youtube_analytics.analysis import (
    SentimentPrediction,
    SentimentRecord,
    SentimentReport,
    SentimentScores,
    SentimentSourceError,
    analyze_sentiment,
)
from youtube_analytics.models import RunStatus
from youtube_analytics.preprocessing import SourceRecord, process_source

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)
POSITIVE = SentimentScores(negative=0.1, neutral=0.1, positive=0.8)
NEGATIVE = SentimentScores(negative=0.8, neutral=0.1, positive=0.1)


class FakeAnalyzer:
    adapter_id = "fake"
    model_id = "fake-model"

    def __init__(self, fail_on_call=None, error=RuntimeError):
        self.calls = []
        self.fail_on_call = fail_on_call
        self.error = error

    def predict(self, texts, languages):
        self.calls.append((list(texts), list(languages)))
        if len(self.calls) == self.fail_on_call:
            raise self.error("model crashed")
        return [
            SentimentPrediction.from_scores(
                NEGATIVE if "плохо" in text or "bad" in text else POSITIVE
            )
            for text in texts
        ]


def record(identifier, text, parent_id=None):
    return SourceRecord(
        record_id=identifier,
        group_id="video",
        parent_id=parent_id,
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


RECORDS = [
    record("ru", "Спасибо автору, очень полезное и интересное видео"),
    record("en", "This is bad, I really did not like this video"),
    record("reply", "Это очень плохо, ты вообще не прав в этом споре", "ru"),
    record("mention", "@user Спасибо автору, очень полезное и интересное видео тоже"),
    record("emoji", "❤❤❤"),
    record("empty", "   "),
    record("spam", "смотри https://example.com"),
]


@pytest.fixture
def prepared(tmp_path):
    report = process_source(MemorySource(tmp_path, RECORDS))
    assert report.status == RunStatus.COMPLETED
    return report


def saved(report):
    return [
        SentimentRecord.model_validate_json(line)
        for line in report.files["sentiment"].read_text().splitlines()
    ]


def test_eligible_records_are_analyzed_with_groups_and_scopes(prepared):
    analyzer = FakeAnalyzer()

    report = analyze_sentiment(prepared.files["report"], analyzer=analyzer)

    assert report.status == RunStatus.COMPLETED
    assert report.model_id == "fake-model"
    assert report.retention == prepared.retention
    counters = report.counters
    assert (counters.input_records, counters.eligible_records) == (7, 5)
    assert (counters.skipped_records, counters.analyzed_records) == (2, 5)
    assert counters.label_counts == {
        "ru": {"positive": 2, "negative": 1},
        "en": {"negative": 1},
        "emoji": {"positive": 1},
    }
    assert counters.scope_counts == {
        "video": {"positive": 2, "negative": 1},
        "reply": {"negative": 1},
        "mention": {"positive": 1},
    }
    rows = {row.comment_id: row for row in saved(report)}
    assert set(rows) == {"ru", "en", "reply", "mention", "emoji"}
    assert rows["emoji"].language is None
    assert rows["reply"].scope == "reply"
    assert rows["mention"].scope == "mention"
    assert rows["ru"].processing_id == prepared.processing_id
    assert "[MENTION]" in analyzer.calls[0][0][3]
    assert (
        SentimentReport.model_validate_json(report.files["report"].read_text())
        == report
    )


def test_records_in_unsupported_languages_are_counted_separately(prepared):
    analyzer = FakeAnalyzer()
    analyzer.languages = frozenset({"ru"})

    report = analyze_sentiment(prepared.files["report"], analyzer=analyzer)

    counters = report.counters
    assert report.status == RunStatus.COMPLETED
    assert (counters.input_records, counters.skipped_records) == (7, 2)
    assert (counters.unsupported_records, counters.eligible_records) == (2, 3)
    assert counters.analyzed_records == 3
    assert set(counters.label_counts) == {"ru"}
    assert all(
        language == "ru" for _, languages in analyzer.calls for language in languages
    )
    assert {row.comment_id for row in saved(report)} == {"ru", "reply", "mention"}


def test_results_stay_inside_preprocessing_result(prepared):
    report = analyze_sentiment(prepared.files["report"], analyzer=FakeAnalyzer())

    folder = prepared.files["report"].parent / "sentiment"
    assert report.files["sentiment"].parent.parent == folder
    assert {path.name for path in report.files["report"].parent.iterdir()} == {
        "sentiment.jsonl",
        "sentiment_report.json",
    }
    assert not list(folder.glob(".*.tmp"))


def test_records_are_sent_in_chunks(prepared):
    analyzer = FakeAnalyzer()

    report = analyze_sentiment(
        prepared.files["report"], analyzer=analyzer, chunk_size=2
    )

    assert [len(texts) for texts, _ in analyzer.calls] == [2, 2, 1]
    assert report.counters.analyzed_records == 5


def test_model_failure_keeps_finished_chunks(prepared):
    report = analyze_sentiment(
        prepared.files["report"], analyzer=FakeAnalyzer(fail_on_call=2), chunk_size=2
    )

    assert report.status == RunStatus.PARTIAL
    assert report.errors[0].code == "model_failed"
    assert report.counters.analyzed_records == 2
    assert len(saved(report)) == 2
    assert "model crashed" not in report.model_dump_json()


def test_interrupt_keeps_finished_chunks(prepared):
    report = analyze_sentiment(
        prepared.files["report"],
        analyzer=FakeAnalyzer(fail_on_call=2, error=KeyboardInterrupt),
        chunk_size=2,
    )

    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.analyzed_records == 2
    assert len(saved(report)) == 2


def test_invalid_prepared_record_discards_output(prepared):
    journal = prepared.files["prepared_comments"]
    lines = journal.read_text().splitlines(keepends=True)
    journal.write_text("".join(lines[:2]) + '{"broken": true}\n' + "".join(lines[3:]))

    report = analyze_sentiment(prepared.files["report"], analyzer=FakeAnalyzer())

    assert report.status == RunStatus.FAILED
    assert (report.errors[0].code, report.errors[0].line_number) == (
        "invalid_prepared_record",
        3,
    )
    assert report.counters.analyzed_records == 0
    assert saved(report) == []


def test_changed_source_is_detected(prepared, monkeypatch):
    analyzer = FakeAnalyzer()
    journal = prepared.files["prepared_comments"]
    original = analyzer.predict

    def change(texts, languages):
        journal.write_text(journal.read_text() + "\n")
        return original(texts, languages)

    monkeypatch.setattr(analyzer, "predict", change)

    report = analyze_sentiment(prepared.files["report"], analyzer=analyzer)

    assert report.status == RunStatus.FAILED
    assert report.errors[0].code == "source_changed"


@pytest.mark.parametrize("content", ["{}", "not json"])
def test_invalid_report_is_rejected_before_work(prepared, content):
    prepared.files["report"].write_text(content)

    with pytest.raises(SentimentSourceError, match="process-export"):
        analyze_sentiment(prepared.files["report"], analyzer=FakeAnalyzer())
    assert not (prepared.files["report"].parent / "sentiment").exists()


def test_console_runs_analysis_and_prints_shares(prepared, monkeypatch, capsys):
    answers = iter(
        [
            "analyze-sentiment",
            "",
            str(prepared.files["report"]),
            "none",
            "analyze-sentiment",
            "back",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(prepared.files["report"].parent / "settings.json")

    output = capsys.readouterr().out
    assert "Нужен путь к preprocessing_report.json" in output
    assert "Анализ тональности завершён. Модель: none." in output
    assert "Записей: 7, допущено: 5, проанализировано: 5, пропущено: 2." in output
    assert "ru: негатив 0 (0%), нейтрально 3 (100%), позитив 0 (0%)" in output
    assert "К видео:" in output and "Ответы:" in output
    assert "Анализ отменён." in output
