import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from youtube_analytics import cli
from youtube_analytics.models import RunStatus
from youtube_analytics.preprocessing import (
    DatasetColumns,
    PreparedComment,
    SourceAdapter,
    SourceReadError,
    open_dataset,
    open_source,
    process_source,
    source_types,
)
from youtube_analytics.preprocessing.sources import files

COLUMNS = DatasetColumns(text="review", label="sentiment")


@pytest.fixture(autouse=True)
def datasets_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "DATASETS_DIR", tmp_path / "datasets")
    return tmp_path / "datasets"


def write(path, content):
    path.write_text(content, encoding="utf-8")
    return path


def prepared(report):
    return [
        PreparedComment.model_validate_json(line)
        for line in report.files["prepared_comments"].read_text().splitlines()
    ]


def code(error):
    return error.value.issue.code, error.value.issue.line_number


def test_csv_and_json_are_registered_adapters(tmp_path):
    path = write(tmp_path / "reviews.csv", "review,sentiment\nХорошо,positive\n")

    adapter = open_source("csv", path=path, columns=COLUMNS)

    assert {"youtube", "csv", "json"} <= set(source_types())
    assert isinstance(adapter, SourceAdapter)
    assert adapter.source_type == "csv"


def test_csv_dataset_is_prepared_without_retention_and_with_labels(
    tmp_path, datasets_dir
):
    path = write(
        tmp_path / "RuReviews 2026.csv",
        "﻿review,sentiment,author\n"
        'Отличный товар,positive,Иван\n"Плохо, не берите",negative,Пётр\n'
        "Отличный товар,positive,Анна\n",
    )

    report = process_source(open_dataset(path, COLUMNS))

    assert report.status == RunStatus.COMPLETED
    assert report.retention is None
    assert report.source.source_type == "csv"
    assert report.source.report_path is None
    assert report.source.run_id == "dataset_RuReviews-2026"
    assert report.counters.input_records == 3
    assert report.counters.duplicate_text_groups == 1
    assert report.files["prepared_comments"].is_relative_to(
        datasets_dir.resolve() / "dataset_RuReviews-2026" / "preprocessing"
    )
    items = prepared(report)
    assert [item.comment_id for item in items] == ["row-2", "row-3", "row-4"]
    assert [item.dataset_label for item in items] == [
        "positive",
        "negative",
        "positive",
    ]
    assert {item.source_type for item in items} == {"csv"}
    assert {item.video_id for item in items} == {"RuReviews-2026"}
    assert items[0].published_at is None
    assert items[0].source_updated_at is None
    assert items[1].masked_text == "Плохо, не берите"
    content = report.files["prepared_comments"].read_text()
    assert "Иван" not in content and "author" not in content


def test_tsv_uses_tab_delimiter(tmp_path):
    path = write(
        tmp_path / "data.tsv", "review\tsentiment\nтекст, с запятой\tneutral\n"
    )

    records = list(open_dataset(path, COLUMNS).iter_records())

    assert records[0].text == "текст, с запятой"
    assert records[0].label == "neutral"


def test_json_array_and_jsonl_keep_ids_dates_and_numeric_labels(tmp_path):
    rows = [
        {"id": 7, "text": "Gut", "date": "2026-11-11T10:00:00+03:00", "score": 5},
        {"id": "b-2", "text": "Bad", "date": "2026-11-12", "score": None},
    ]
    columns = DatasetColumns(
        text="text", record_id="id", published_at="date", label="score"
    )
    array = write(tmp_path / "set.json", json.dumps(rows))
    lines = write(
        tmp_path / "set.jsonl", "\n".join(json.dumps(row) for row in rows) + "\n\n"
    )

    for path in (array, lines):
        records = list(open_dataset(path, columns).iter_records())
        assert [record.record_id for record in records] == ["7", "b-2"]
        assert records[0].published_at == datetime(2026, 11, 11, 7, tzinfo=UTC)
        assert records[0].published_at.tzinfo == UTC
        assert records[1].published_at == datetime(2026, 11, 12, tzinfo=UTC)
        assert records[0].label == "5"
        assert records[1].label is None


def test_group_and_parent_columns_are_supported(tmp_path):
    path = write(
        tmp_path / "threads.csv",
        "id,thread,parent,body\np1,t1,,Вопрос\nr1,t1,p1,Ответ\n",
    )
    columns = DatasetColumns(
        text="body", record_id="id", group_id="thread", parent_id="parent"
    )

    report = process_source(open_dataset(path, columns))

    items = prepared(report)
    assert items[0].parent_id is None
    assert items[1].parent_id == "p1"
    assert items[1].parent_in_corpus is True
    assert {item.video_id for item in items} == {"t1"}


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("data.xml", "<a/>", ("invalid_dataset_file", None)),
        ("data.csv", "", ("invalid_dataset_file", None)),
        (
            "data.csv",
            "other,sentiment\nтекст,positive\n",
            ("invalid_dataset_file", None),
        ),
        ("data.json", '{"review": "текст"}', ("invalid_dataset_file", None)),
        ("data.json", "[{", ("invalid_dataset_file", None)),
        (
            "data.csv",
            b"review,sentiment\n\xff\xfe,positive\n",
            ("invalid_dataset_file", None),
        ),
    ],
)
def test_unreadable_files_are_rejected(tmp_path, name, content, expected):
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        write(path, content)

    with pytest.raises(SourceReadError) as error:
        open_dataset(path, COLUMNS)

    assert code(error) == expected


@pytest.mark.parametrize(
    ("name", "content", "columns", "line"),
    [
        ("data.csv", "review,sentiment\nok,positive\nлишнее,positive,x\n", COLUMNS, 3),
        ("data.jsonl", '{"review": "ok"}\n{"review": 5}\n', COLUMNS, 2),
        ("data.jsonl", '{"review": "ok"}\n[1]\n', COLUMNS, 2),
        ("data.jsonl", '{"review": "ok"}\n{broken\n', COLUMNS, 2),
        ("data.json", '[{"review": "ok"}, {"other": "x"}]', COLUMNS, 2),
        ("data.json", '[{"review": "ok", "sentiment": true}]', COLUMNS, 1),
        (
            "data.json",
            '[{"review": "ok", "id": "с пробелом"}]',
            DatasetColumns(text="review", record_id="id"),
            1,
        ),
        (
            "data.json",
            '[{"review": "ok", "id": ""}]',
            DatasetColumns(text="review", record_id="id"),
            1,
        ),
        (
            "data.json",
            '[{"review": "ok", "date": "вчера"}]',
            DatasetColumns(text="review", published_at="date"),
            1,
        ),
    ],
)
def test_invalid_records_report_line_number(tmp_path, name, content, columns, line):
    path = write(tmp_path / name, content)

    with pytest.raises(SourceReadError) as error:
        open_dataset(path, columns)

    assert code(error) == ("invalid_source_record", line)


def test_format_must_match_file_extension(tmp_path):
    path = write(tmp_path / "data.csv", "review\nтекст\n")

    with pytest.raises(SourceReadError):
        open_source("json", path=path, columns=COLUMNS)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(SourceReadError) as error:
        open_dataset(tmp_path / "missing.csv", COLUMNS)

    assert code(error) == ("invalid_dataset_file", None)


def test_changed_file_fails_processing_without_partial_output(tmp_path):
    path = write(tmp_path / "data.csv", "review\nпервый\nвторой\n")
    source = open_dataset(path, DatasetColumns(text="review"))
    write(path, "review\nпервый\nвторой\nтретий\n")

    report = process_source(source)

    assert report.status == RunStatus.FAILED
    assert report.errors[0].code == "source_changed"
    assert report.files["prepared_comments"].read_text() == ""


def test_columns_must_be_named():
    with pytest.raises(ValidationError):
        DatasetColumns(text=" ")


def test_prepared_youtube_record_still_requires_dates():
    timestamp = datetime(2026, 11, 11, tzinfo=timezone(timedelta(hours=7)))
    base = {
        "source_run_id": "run",
        "comment_id": "c",
        "video_id": "v",
        "config_hash": "0" * 64,
        "masked_text": None,
        "features": None,
        "status": "processing_error",
        "error_code": "rule_processing_failed",
        "privacy_status": "not_evaluated",
        "topic_decision": "processing_error",
        "sentiment_decision": "processing_error",
        "published_at": timestamp,
        "source_updated_at": timestamp,
        "source_collected_at": None,
    }

    with pytest.raises(ValidationError):
        PreparedComment.model_validate(base)
    assert PreparedComment.model_validate(base | {"source_type": "csv"})
    with pytest.raises(ValidationError):
        PreparedComment.model_validate(
            base | {"source_collected_at": timestamp, "dataset_label": "x"}
        )


def test_console_imports_dataset(tmp_path, monkeypatch, capsys):
    path = write(tmp_path / "reviews.csv", "review,sentiment\nХорошо,positive\n")
    answers = iter(
        [
            "process-dataset",
            "",
            str(path),
            "",
            "review",
            "",
            "",
            "sentiment",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Нужен путь к файлу набора" in output
    assert "Колонка с текстом обязательна" in output
    assert "Записей в наборе: 1." in output
    assert "Предобработка завершена." in output
    assert "Для тем: включено 0, исключено 1." in output
    assert "Причины исключения: language_unknown 1." in output
    assert "Языки:" not in output
    assert "Срок проверки данных" not in output


def test_console_reports_bad_dataset_and_cancel(tmp_path, monkeypatch, capsys):
    path = write(tmp_path / "reviews.csv", "other\nХорошо\n")
    answers = iter(
        [
            "process-dataset",
            str(path),
            "review",
            "",
            "",
            "",
            "process-dataset",
            "back",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Не удалось прочитать файл набора" in output
    assert "Импорт отменён." in output


def test_missing_optional_json_keys_become_empty(tmp_path):
    path = write(tmp_path / "data.jsonl", '{"review": "Gut"}\n')

    records = list(open_dataset(path, COLUMNS).iter_records())

    assert records[0].label is None
    assert records[0].record_id == "row-1"
