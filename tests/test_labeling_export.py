import csv
from datetime import UTC, datetime

import pytest
from test_source_adapters import MemorySource

from youtube_analytics import cli
from youtube_analytics.analysis import (
    LabelingError,
    export_labeling_task,
    import_labels,
    parse_quotas,
)
from youtube_analytics.analysis import labels as labels_module
from youtube_analytics.preprocessing import SourceRecord, process_source

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)
RU = [
    "Спасибо автору, очень полезное и интересное видео номер {}",
    "Это ужасно скучное видео, зря потратил время номер {}",
]
EN = "Thanks for the video, it was really helpful number {}"


def record(identifier, text, video="video"):
    return SourceRecord(
        record_id=identifier,
        group_id=video,
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "labeling" / "labels.csv"
    monkeypatch.setattr(labels_module, "LABELS_PATH", path)
    return path


@pytest.fixture
def report(tmp_path):
    records = [record(f"ru{n}", RU[n % 2].format(n)) for n in range(10)]
    records += [record(f"en{n}", EN.format(n), video=f"v{n % 2}") for n in range(6)]
    records += [
        record("dup", RU[0].format(0)),
        record("emoji", "❤❤❤"),
        record("empty", "  "),
        record("de", "Danke für das Video, es war wirklich sehr hilfreich"),
    ]
    prepared = process_source(MemorySource(tmp_path / "run", records))
    return prepared.files["report"]


def read_task(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(
    ("value", "expected"),
    [("ru=200,en=200", {"ru": 200, "en": 200}), (" DE=5 ", {"de": 5})],
)
def test_quotas_are_parsed(value, expected):
    assert parse_quotas(value) == expected


@pytest.mark.parametrize("value", ["", "ru", "ru=0", "ru=x", "rus=5", "12=5"])
def test_invalid_quotas_are_rejected(value):
    with pytest.raises(LabelingError):
        parse_quotas(value)


def test_task_takes_quota_per_language_without_duplicates(store, report, tmp_path):
    task = export_labeling_task(
        [report], {"ru": 4, "en": 10}, seed=1, output_dir=tmp_path / "tasks"
    )

    rows = read_task(task.path)
    assert list(rows[0]) == [
        "comment_id",
        "run_id",
        "language",
        "text",
        "label",
        "annotator",
    ]
    assert task.counts == {"ru": 4, "en": 6}
    assert task.available == {"ru": 10, "en": 6}
    assert [row["language"] for row in rows] == ["ru"] * 4 + ["en"] * 6
    assert len({row["comment_id"] for row in rows}) == 10
    assert "dup" not in {row["comment_id"] for row in rows}
    assert not {"emoji", "empty", "de"} & {row["comment_id"] for row in rows}
    assert all(row["label"] == "" for row in rows)
    assert task.review_due_at is not None


def test_same_seed_gives_same_sample(store, report, tmp_path):
    first = export_labeling_task([report], {"ru": 3}, seed=7, output_dir=tmp_path / "a")
    second = export_labeling_task(
        [report], {"ru": 3}, seed=7, output_dir=tmp_path / "b"
    )

    assert read_task(first.path) == read_task(second.path)


def test_per_video_limit(store, report, tmp_path):
    task = export_labeling_task(
        [report], {"en": 6}, per_video=2, seed=1, output_dir=tmp_path / "tasks"
    )

    assert task.counts == {"en": 4}


def test_labeled_comments_are_not_exported_again(store, report, tmp_path):
    first = export_labeling_task(
        [report], {"ru": 4}, seed=1, output_dir=tmp_path / "t1"
    )
    rows = read_task(first.path)
    for row in rows:
        row["label"] = "positive"
    with first.path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import_labels(first.path)

    second = export_labeling_task(
        [report], {"ru": 10}, seed=1, output_dir=tmp_path / "t2"
    )

    assert second.available == {"ru": 6}
    assert not {row["comment_id"] for row in rows} & {
        row["comment_id"] for row in read_task(second.path)
    }


def test_nothing_new_is_reported(store, report, tmp_path):
    with pytest.raises(LabelingError, match="Нет новых"):
        export_labeling_task([report], {"pl": 5}, output_dir=tmp_path / "tasks")


def test_bad_report_is_reported(store, tmp_path):
    bad = tmp_path / "preprocessing_report.json"
    bad.write_text("{}")

    with pytest.raises(LabelingError, match="process-export"):
        export_labeling_task([bad], {"ru": 1}, output_dir=tmp_path / "tasks")


def test_console_export(store, report, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "youtube_analytics.analysis.labeling.TASKS_DIR", tmp_path / "tasks"
    )
    answers = iter(["export-labeling", "", str(report), "", "ru", "ru=2,en=1", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Нужен хотя бы один отчёт предобработки" in output
    assert "Квоты пишутся так" in output
    assert "ru: выбрано 2 из 2, доступно новых 10." in output
    assert "en: выбрано 1 из 1, доступно новых 6." in output
    assert "Файл содержит тексты YouTube" in output
    assert len(list((tmp_path / "tasks").glob("task_*.csv"))) == 1
