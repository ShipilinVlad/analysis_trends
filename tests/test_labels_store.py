import csv

import pytest

from youtube_analytics import cli
from youtube_analytics.analysis import (
    LabelsError,
    import_labels,
    load_labels,
    normalize_label,
    save_labels,
)
from youtube_analytics.analysis import labels as labels_module


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "labeling" / "labels.csv"
    monkeypatch.setattr(labels_module, "LABELS_PATH", path)
    return path


def labeled_file(path, rows, header=("comment_id", "language", "text", "label")):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("positive", "positive"),
        (" NEG ", "negative"),
        ("neautral", "neutral"),
        ("Skip", "skip"),
        ("позитив", "positive"),
        ("posiitve", None),
        ("", None),
    ],
)
def test_labels_are_normalized(value, expected):
    assert normalize_label(value) == expected


def test_import_keeps_only_ids_and_labels(store, tmp_path):
    source = labeled_file(
        tmp_path / "task.csv",
        [
            ("a1", "ru", "Секретный текст", "positive"),
            ("a2", "en", "Private text", "NEG"),
            ("a3", "ru", "Ещё не размечено", ""),
            ("a4", "", "Обрывок", "skip"),
        ],
    )

    result = import_labels(source, default_annotator="user")

    assert (result.added, result.updated, result.unchanged) == (3, 0, 0)
    assert (result.empty, result.entries) == (1, 3)
    content = store.read_text(encoding="utf-8")
    assert "Секретный" not in content and "Private" not in content
    assert content.splitlines()[0] == "comment_id,label,annotator,language,labeled_at"
    entries = load_labels()
    assert entries["a2"].label == "negative"
    assert entries["a2"].language == "en"
    assert entries["a4"].language is None
    assert entries["a1"].annotator == "user"
    assert not list(store.parent.glob(".*.tmp"))


def test_reimport_updates_changed_labels_and_keeps_others(store, tmp_path):
    first = labeled_file(
        tmp_path / "first.csv",
        [("a1", "ru", "t", "positive"), ("a2", "ru", "t", "neutral")],
    )
    second = labeled_file(
        tmp_path / "second.csv",
        [
            ("a1", "ru", "t", "positive"),
            ("a2", "ru", "t", "negative"),
            ("a3", "ru", "t", "neutral"),
        ],
    )
    import_labels(first)

    result = import_labels(second)

    assert (result.added, result.updated, result.unchanged) == (1, 1, 1)
    assert {key: entry.label for key, entry in load_labels().items()} == {
        "a1": "positive",
        "a2": "negative",
        "a3": "neutral",
    }


def test_annotator_column_wins_over_default(store, tmp_path):
    source = labeled_file(
        tmp_path / "task.csv",
        [("a1", "positive", "claude"), ("a2", "neutral", "")],
        header=("comment_id", "label", "annotator"),
    )

    import_labels(source, default_annotator="user")

    entries = load_labels()
    assert (entries["a1"].annotator, entries["a2"].annotator) == ("claude", "user")


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("a1", "ru", "t", "posiitve")], "строка 2: метка «posiitve»"),
        ([("a1", "ru", "t", "positive"), ("a1", "ru", "t", "negative")], "повтор"),
        ([("bad id", "ru", "t", "positive")], "некорректные поля"),
        ([("a1", "RUS", "t", "positive")], "некорректные поля"),
    ],
)
def test_problems_block_whole_import(store, tmp_path, rows, message):
    source = labeled_file(tmp_path / "task.csv", rows)

    with pytest.raises(LabelsError, match=message):
        import_labels(source)
    assert not store.exists()


def test_missing_columns_and_files_are_reported(store, tmp_path):
    with pytest.raises(LabelsError, match="comment_id и label"):
        import_labels(labeled_file(tmp_path / "bad.csv", [("a1",)], header=("id",)))
    with pytest.raises(LabelsError):
        import_labels(tmp_path / "missing.csv")


def test_broken_store_is_not_overwritten(store, tmp_path):
    store.parent.mkdir(parents=True)
    store.write_text("id,label\n", encoding="utf-8")

    with pytest.raises(LabelsError, match="заголовок"):
        import_labels(
            labeled_file(tmp_path / "task.csv", [("a1", "ru", "t", "positive")])
        )
    assert store.read_text(encoding="utf-8") == "id,label\n"


def test_store_rejects_duplicates_and_bad_rows(store):
    store.parent.mkdir(parents=True)
    header = "comment_id,label,annotator,language,labeled_at\n"
    row = "a1,positive,user,ru,2026-12-01T00:00:00+00:00\n"
    store.write_text(header + row + row, encoding="utf-8")
    with pytest.raises(LabelsError, match="Повтор"):
        load_labels()
    store.write_text(header + "a1,great,user,ru,2026-12-01T00:00:00+00:00\n")
    with pytest.raises(LabelsError, match="Строка: 2"):
        load_labels()


def test_save_and_load_round_trip(store):
    assert load_labels() == {}
    save_labels({})
    assert load_labels() == {}


def test_console_imports_labels(store, tmp_path, monkeypatch, capsys):
    source = labeled_file(
        tmp_path / "task.csv",
        [
            ("a1", "ru", "t", "positive"),
            ("a2", "en", "t", "negative"),
            ("a3", "ru", "t", ""),
        ],
    )
    answers = iter(
        ["import-labels", "", str(source), "", "import-labels", "back", "exit"]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    cli.run_console(tmp_path / "settings.json")

    output = capsys.readouterr().out
    assert "Нужен путь к файлу с колонками comment_id и label" in output
    assert (
        "Добавлено: 2, обновлено: 0, без изменений: 0, без метки: 1. Всего в хранилище: 2."
        in output
    )
    assert "  en: negative 1" in output
    assert "  ru: positive 1" in output
    assert "Тексты в нём не хранятся" in output
    assert "Импорт разметки отменён." in output
