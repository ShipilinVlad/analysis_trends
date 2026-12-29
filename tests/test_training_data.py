from collections import Counter
from datetime import UTC, datetime

import pytest
from test_source_adapters import MemorySource

from youtube_analytics.analysis import (
    LabelEntry,
    TrainingDataError,
    collect_examples,
    split_of,
)
from youtube_analytics.preprocessing import SourceRecord, process_source

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)
TEXTS = [
    "Спасибо автору, очень полезное и интересное видео",
    "Это ужасно скучное видео, зря потратил время",
    "Обычное видео про погоду в нашем городе",
    "Thanks for the video, it was really helpful",
    "Это ужасно скучное  ВИДЕО, зря потратил время",
    "Это ужасно скучное видео, зря потратил время!",
]


def record(identifier, text, label=None):
    return SourceRecord(
        record_id=identifier,
        group_id="video",
        text=text,
        label=label,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


def entry(comment_id, label, annotator="user"):
    return LabelEntry(
        comment_id=comment_id,
        label=label,
        annotator=annotator,
        labeled_at=TIMESTAMP,
    )


@pytest.fixture
def youtube_report(tmp_path):
    records = [record(f"c{n}", text) for n, text in enumerate(TEXTS)]
    records.append(record("emoji", "❤❤❤"))
    records.append(record("empty", "  "))
    return process_source(MemorySource(tmp_path / "yt", records)).files["report"]


@pytest.fixture
def dataset_report(tmp_path):
    records = [
        record("d0", "Отличный товар, всем советую купить", "pos"),
        record("d1", "Товар пришёл сломанный, деньги не вернули", "2"),
        record("d2", "Товар как товар, ничего особенного", "neautral"),
        record("d3", "Без метки совсем ничего не понятно тут"),
    ]
    return process_source(
        MemorySource(tmp_path / "ds", records, source_type="csv")
    ).files["report"]


def test_split_is_stable_and_ignores_case_and_spaces():
    assert split_of("Привет  Мир") == split_of("привет мир")
    shares = Counter(split_of(f"комментарий номер {n}") for n in range(3000))
    assert 0.66 < shares["train"] / 3000 < 0.74
    assert 0.12 < shares["validation"] / 3000 < 0.18
    assert 0.12 < shares["test"] / 3000 < 0.18


def test_store_labels_are_joined_by_comment_id(youtube_report):
    labels = {
        "c0": entry("c0", "positive"),
        "c1": entry("c1", "negative"),
        "c2": entry("c2", "skip"),
        "c3": entry("c3", "positive", annotator="claude"),
        "c4": entry("c4", "positive"),
        "emoji": entry("emoji", "positive"),
    }

    data = collect_examples([youtube_report], labels=labels)

    assert [example.comment_id for example in data.examples] == [
        "c0",
        "c1",
        "c3",
        "emoji",
    ]
    assert data.examples[-1].language is None
    assert all(example.label_source == "store" for example in data.examples)
    assert data.counters["skipped"] == 1
    assert (data.counters["duplicates"], data.counters["conflicts"]) == (1, 1)
    assert data.counters["unlabeled"] == 1
    assert data.review_due_at is not None
    assert data.examples[0].split == split_of(TEXTS[0])


def test_annotator_filter(youtube_report):
    labels = {
        "c0": entry("c0", "positive"),
        "c3": entry("c3", "positive", annotator="claude"),
    }

    data = collect_examples([youtube_report], labels=labels, annotators=["user"])

    assert [example.comment_id for example in data.examples] == ["c0"]


def test_dataset_labels_with_mapping(dataset_report):
    data = collect_examples([dataset_report], label_mapping={"2": "negative"})

    assert {example.comment_id: example.label for example in data.examples} == {
        "d0": "positive",
        "d1": "negative",
        "d2": "neutral",
    }
    assert data.counters["unlabeled"] == 1
    assert data.review_due_at is None
    assert set(data.sources.values()) == {"csv"}


def test_store_wins_over_dataset_label_and_unknown_labels_are_counted(
    dataset_report,
):
    data = collect_examples([dataset_report], labels={"d0": entry("d0", "negative")})

    labels = {example.comment_id: example.label for example in data.examples}
    assert labels["d0"] == "negative"
    assert "d1" not in labels
    assert data.counters["unmapped"] == 1


def test_dataset_labels_can_be_ignored(dataset_report):
    with pytest.raises(TrainingDataError, match="Нет размеченных"):
        collect_examples([dataset_report], use_dataset_labels=False)


def test_several_reports_are_combined(youtube_report, dataset_report):
    data = collect_examples(
        [youtube_report, dataset_report, youtube_report],
        labels={"c0": entry("c0", "positive")},
    )

    assert len(data.examples) == 3
    assert (
        sum(len(data.subset(split)) for split in ("train", "validation", "test")) == 3
    )


def test_bad_report_is_reported(tmp_path):
    bad = tmp_path / "preprocessing_report.json"
    bad.write_text("{}")

    with pytest.raises(TrainingDataError, match="process-export"):
        collect_examples([bad])
