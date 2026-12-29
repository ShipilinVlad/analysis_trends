import signal
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from youtube_analytics import youtube_client
from youtube_analytics.errors import StorageError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    InvalidRecord,
    Operation,
    RecordIssue,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import (
    PreparedComment,
    PreprocessingReport,
    PreprocessingSettings,
    SourceReadError,
    pipeline,
    process_export,
    records,
)
from youtube_analytics.preprocessing.storage import PreparedStorage
from youtube_analytics.storage import RunStorage


def comment(identifier, text="текст", parent_id=None, video_id="video"):
    timestamp = datetime(2026, 11, 11, tzinfo=UTC)
    return CommentRecord(
        comment_id=identifier,
        video_id=video_id,
        parent_id=parent_id,
        text=text,
        published_at=timestamp,
        updated_at=timestamp,
        collected_at=timestamp,
    )


def source(root, comments, status=RunStatus.COMPLETED):
    storage = RunStorage.create(CollectionSettings(output_dir=root))
    storage.append_comments(comments)
    storage.write_report(
        RunReport.model_validate(
            storage.report.model_dump()
            | {
                "status": status,
                "finished_at": storage.report.started_at + timedelta(seconds=1),
            }
        )
    )
    return storage


def prepared(report):
    return [
        PreparedComment.model_validate_json(line)
        for line in report.files["prepared_comments"].read_text().splitlines()
    ]


def assert_saved(report):
    assert (
        PreprocessingReport.model_validate_json(report.files["report"].read_text())
        == report
    )
    rows = prepared(report)
    assert len(rows) == report.counters.output_records
    assert (
        len([row for row in rows if row.status == "processing_error"])
        == report.counters.processing_errors
    )
    assert (
        len([row for row in rows if row.topic_exclusion_reason == "empty_text"])
        == report.counters.excluded_records
    )
    ready = [row for row in rows if row.status == "prepared"]
    counters = report.counters
    assert counters.topic_included == sum(
        row.topic_decision == "included" for row in ready
    )
    assert counters.sentiment_included == sum(
        row.sentiment_decision == "included" for row in ready
    )
    assert counters.topic_exclusions == dict(
        Counter(
            row.topic_exclusion_reason for row in ready if row.topic_exclusion_reason
        )
    )
    assert counters.sentiment_exclusions == dict(
        Counter(
            row.sentiment_exclusion_reason
            for row in ready
            if row.sentiment_exclusion_reason
        )
    )
    assert counters.language_counts == dict(
        Counter(row.language for row in ready if row.language)
    )
    assert {path.name for path in report.files["report"].parent.iterdir()} == {
        "prepared_comments.jsonl",
        "preprocessing_report.json",
    }
    assert not list(report.files["report"].parent.parent.glob(".*.tmp"))


def test_two_passes_groups_and_parent_links_without_source_changes(
    tmp_path, monkeypatch
):
    comments = [
        comment("reply", "  Одинаково\r\nДа ", "parent"),
        comment("other", "Одинаково\nДа"),
        comment("parent", "Родитель"),
        comment("missing", "Ответ", "absent"),
        comment("foreign", "Другой", "parent", "other-video"),
        comment("empty", " \t "),
        comment("mail-a", "a@example.com"),
        comment("mail-b", "b@example.com"),
    ]
    storage = source(tmp_path, comments)
    originals = {path: path.read_bytes() for path in storage.directory.iterdir()}
    build = Mock(side_effect=AssertionError("API must not be called"))
    monkeypatch.setattr(youtube_client, "build", build)
    report = process_export(storage.report_path)
    rows = prepared(report)
    assert report.status == RunStatus.COMPLETED
    assert report.input_complete
    assert report.counters.input_records == report.counters.output_records == 8
    assert report.counters.prepared_records == 8
    assert report.counters.excluded_records == 1
    assert report.counters.replies_with_parent == 1
    assert report.counters.replies_without_parent == 2
    assert rows[0].parent_in_corpus is True
    assert rows[3].parent_in_corpus is rows[4].parent_in_corpus is False
    assert rows[0].duplicate_group_id == rows[1].duplicate_group_id == "exact-000001"
    assert report.counters.duplicate_text_groups == 1
    assert report.counters.duplicate_text_records == 2
    assert rows[6].masked_text == rows[7].masked_text == "[EMAIL]"
    assert rows[6].duplicate_group_id is rows[7].duplicate_group_id is None
    assert report.retention == storage.report.retention
    assert {path: path.read_bytes() for path in originals} == originals
    build.assert_not_called()
    assert_saved(report)


def test_duplicate_ids_keep_first_and_do_not_create_text_duplicates(tmp_path):
    storage = source(
        tmp_path,
        [
            comment("same", "Первый"),
            comment("same", "Второй"),
            comment("new", "Второй"),
        ],
    )
    report = process_export(storage.report_path)
    assert report.status == RunStatus.PARTIAL
    assert report.input_complete
    assert report.counters.input_records == 3
    assert report.counters.output_records == 2
    assert report.counters.duplicate_ids == 1
    assert report.counters.duplicate_text_groups == 0
    assert [row.masked_text for row in prepared(report)] == ["Первый", "Второй"]
    assert_saved(report)


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.PARTIAL])
def test_empty_source_has_empty_file_and_correct_status(tmp_path, status):
    storage = source(tmp_path, [], status)
    report = process_export(storage.report_path)
    assert report.status == status
    assert report.input_complete
    assert report.counters.input_records == 0
    assert prepared(report) == []
    assert_saved(report)


def test_reprocessing_creates_independent_reproducible_results(tmp_path):
    storage = source(tmp_path, [comment("one", "Повтор"), comment("two", "Повтор")])
    first = process_export(storage.report_path)
    original = {path: path.read_bytes() for path in first.files.values()}
    second = process_export(storage.report_path)
    assert first.processing_id != second.processing_id
    assert (
        first.files["prepared_comments"].read_bytes()
        == second.files["prepared_comments"].read_bytes()
    )
    assert {path: path.read_bytes() for path in original} == original
    assert first.retention == second.retention
    assert_saved(first)
    assert_saved(second)


def test_rule_error_is_one_output_record_and_next_comment_is_processed(
    tmp_path, monkeypatch
):
    storage = source(
        tmp_path, [comment("first", "private@example.com"), comment("second", "Дальше")]
    )
    original = records.prepare_text
    monkeypatch.setattr(
        records,
        "prepare_text",
        Mock(
            side_effect=[
                ValueError("private@example.com secret-key"),
                original("Дальше"),
            ]
        ),
    )
    report = process_export(
        storage.report_path,
        settings=PreprocessingSettings(frequent_names_min_comments=0),
    )
    assert report.status == RunStatus.PARTIAL
    assert report.counters.processing_errors == 1
    assert [row.status for row in prepared(report)] == ["processing_error", "prepared"]
    assert "private@example.com" not in report.files["prepared_comments"].read_text()
    assert "secret-key" not in report.files["report"].read_text()
    assert_saved(report)


@pytest.mark.parametrize("damage", ["truncated", "count"])
def test_bad_source_publishes_only_empty_failed_result_and_diagnostic(tmp_path, damage):
    storage = source(tmp_path, [comment("one"), comment("two")])
    if damage == "truncated":
        with storage.journal_path.open("ab") as target:
            target.write(b'{"private-key":')
    else:
        storage.journal_path.write_text(comment("one").model_dump_json() + "\n")
    report = process_export(storage.report_path)
    assert report.status == RunStatus.FAILED
    assert not report.input_complete
    assert report.counters.output_records == 0
    assert prepared(report) == []
    assert report.errors[0].code == (
        "invalid_source_record" if damage == "truncated" else "source_count_mismatch"
    )
    assert "private-key" not in report.model_dump_json()
    assert_saved(report)


def test_source_change_during_second_pass_discards_mixed_results(tmp_path):
    storage = source(tmp_path, [comment("one"), comment("two")])

    def mutate(progress):
        if progress.phase == "preparation" and progress.records == 1:
            with storage.journal_path.open("a") as target:
                target.write("\n")

    report = process_export(storage.report_path, on_progress=mutate)
    assert report.status == RunStatus.FAILED
    assert report.errors[0].code == "source_changed"
    assert prepared(report) == []
    assert_saved(report)


def test_source_change_before_atomic_publication_is_checked(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one")])
    original = PreparedStorage.publish
    changed = False

    def mutate(self, report, before_publish=None):
        nonlocal changed
        if not changed:
            with storage.report_path.open("a") as target:
                target.write(" ")
            changed = True
        return original(self, report, before_publish)

    monkeypatch.setattr(PreparedStorage, "publish", mutate)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.FAILED
    assert report.errors[0].code == "source_changed"
    assert prepared(report) == []
    assert_saved(report)


@pytest.mark.parametrize("phase,number", [("index", 1), ("preparation", 1)])
def test_interrupt_publishes_consistent_partial_pair_and_removes_index(
    tmp_path, phase, number
):
    storage = source(tmp_path, [comment("one", "Повтор"), comment("two", "Повтор")])

    def interrupt(progress):
        if progress.phase == phase and progress.records == number:
            raise KeyboardInterrupt

    report = process_export(storage.report_path, on_progress=interrupt)
    assert report.status == RunStatus.INTERRUPTED
    assert not report.input_complete
    assert report.counters.output_records == (1 if phase == "preparation" else 0)
    if phase == "preparation":
        assert (
            report.counters.duplicate_text_groups
            == report.counters.duplicate_text_records
            == 1
        )
    assert not report.errors
    assert_saved(report)


def test_real_sigint_during_row_write_keeps_row_and_counts_together(
    tmp_path, monkeypatch
):
    storage = source(tmp_path, [comment("one"), comment("two")])
    original = PreparedStorage.append

    def interrupt(self, row):
        original(self, row)
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(PreparedStorage, "append", interrupt)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.INTERRUPTED
    assert report.counters.output_records == 1
    assert_saved(report)


def test_sigint_during_atomic_rename_updates_final_report(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one")])
    original = Path.rename

    def interrupt(self, target):
        result = original(self, target)
        if self.name.endswith(".tmp"):
            signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(Path, "rename", interrupt)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.INTERRUPTED
    assert report.input_complete
    assert report.counters.output_records == 1
    assert_saved(report)


def test_write_failure_preserves_committed_prefix_and_source(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one"), comment("two")])
    originals = {path: path.read_bytes() for path in storage.directory.iterdir()}
    original = PreparedStorage.append

    def fail(self, row):
        if row.comment_id == "two":
            raise StorageError("private-key")
        original(self, row)

    monkeypatch.setattr(PreparedStorage, "append", fail)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.PARTIAL
    assert report.counters.output_records == 1
    assert report.errors[0].code == "output_write_failed"
    assert "private-key" not in report.model_dump_json()
    assert {path: path.read_bytes() for path in originals} == originals
    assert_saved(report)


def test_sqlite_failure_cannot_leave_unaccounted_output_row(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one")])
    monkeypatch.setattr(
        pipeline.CommentIndex,
        "finish_record",
        Mock(side_effect=sqlite3.OperationalError("private")),
    )
    report = process_export(storage.report_path)
    assert report.status == RunStatus.FAILED
    assert report.counters.output_records == 0
    assert prepared(report) == []
    assert_saved(report)


def test_publish_failure_does_not_damage_previous_run(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one")])
    first = process_export(storage.report_path)
    before = {path: path.read_bytes() for path in first.files.values()}
    monkeypatch.setattr(Path, "rename", Mock(side_effect=OSError("private-key")))
    with pytest.raises(StorageError):
        process_export(storage.report_path)
    assert {path: path.read_bytes() for path in before} == before
    assert not list(first.files["report"].parent.parent.glob(".*.tmp"))


def test_invalid_report_does_not_create_processing_output(tmp_path):
    path = tmp_path / "report.json"
    path.write_text("invalid")
    with pytest.raises(SourceReadError):
        process_export(path)
    assert not (tmp_path / "preprocessing").exists()


def test_groups_use_unmasked_normalized_text_and_skip_invisible_empty_text(tmp_path):
    texts = [
        "a@example.com",
        "b@example.com",
        "e\u0301",
        "a@example.com",
        "b@example.com",
        "é",
        "",
        "\u200b",
        "ДА",
        "да",
    ]
    storage = source(
        tmp_path, [comment(f"id-{number}", text) for number, text in enumerate(texts)]
    )
    report = process_export(storage.report_path)
    rows = prepared(report)
    assert [row.duplicate_group_id for row in rows] == [
        "exact-000001",
        "exact-000002",
        "exact-000003",
        "exact-000001",
        "exact-000002",
        "exact-000003",
        None,
        None,
        None,
        None,
    ]
    assert report.counters.duplicate_text_groups == 3
    assert report.counters.duplicate_text_records == 6
    assert report.counters.excluded_records == 2
    for path in report.files.values():
        assert "a@example.com" not in path.read_text()
        assert "b@example.com" not in path.read_text()
    assert_saved(report)


def test_source_is_still_checked_after_output_write_error(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one"), comment("two")])
    original = PreparedStorage.append

    def change_and_fail(self, row):
        if row.comment_id == "two":
            with storage.journal_path.open("a") as target:
                target.write("\n")
            raise StorageError("write failed")
        original(self, row)

    monkeypatch.setattr(PreparedStorage, "append", change_and_fail)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.FAILED
    assert [error.code for error in report.errors] == [
        "output_write_failed",
        "source_changed",
    ]
    assert prepared(report) == []
    assert_saved(report)


def test_partial_row_write_is_rolled_back_before_publication(tmp_path, monkeypatch):
    storage = source(tmp_path, [comment("one"), comment("two")])
    original = PreparedStorage.append

    class FailingWriter:
        def __init__(self, target):
            self.target = target

        def __getattr__(self, name):
            return getattr(self.target, name)

        def write(self, text):
            self.target.write(text[:15])
            self.target.flush()
            raise OSError("private-key")

    def fail(self, row):
        if row.comment_id == "two":
            self.journal = FailingWriter(self.journal)
        original(self, row)

    monkeypatch.setattr(PreparedStorage, "append", fail)
    report = process_export(storage.report_path)
    assert report.status == RunStatus.PARTIAL
    assert report.counters.output_records == 1
    assert [row.comment_id for row in prepared(report)] == ["one"]
    assert "private-key" not in report.model_dump_json()
    assert_saved(report)


def test_source_data_errors_remain_visible_without_importing_invalid_records(tmp_path):
    storage = source(tmp_path, [comment("one")], RunStatus.PARTIAL)
    storage.append_invalid_records(
        [
            InvalidRecord(
                operation=Operation.TOP_LEVEL_COMMENTS,
                video_id="video",
                collected_at=datetime.now(UTC),
                item_index=1,
                issues=(RecordIssue(field="textDisplay", code="missing"),),
            )
        ]
    )
    before = storage.invalid_path.read_bytes()
    report = process_export(storage.report_path)
    assert report.status == RunStatus.PARTIAL
    assert report.source.data_errors
    assert report.source.invalid_records == 1
    assert report.counters.output_records == 1
    assert storage.invalid_path.read_bytes() == before
    assert_saved(report)


@pytest.mark.parametrize("failure", ["report", "fsync"])
def test_final_write_failure_leaves_no_half_published_folder(
    tmp_path, monkeypatch, failure
):
    storage = source(tmp_path, [comment("one")])
    if failure == "report":
        original = Path.open

        def fail(path, *args, **kwargs):
            if path.name == "preprocessing_report.json":
                raise PermissionError("private-key")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", fail)
    else:
        monkeypatch.setattr(
            "youtube_analytics.preprocessing.storage.os.fsync",
            Mock(side_effect=OSError("private-key")),
        )
    with pytest.raises(StorageError):
        process_export(storage.report_path)
    assert list((storage.directory / "preprocessing").iterdir()) == []
    assert storage.report_path.exists()


def test_report_distinguishes_number_of_masks_from_number_of_flagged_comments(tmp_path):
    storage = source(
        tmp_path,
        [
            comment(
                "one",
                "a@example.com b@example.com @name https://example.com +79991234567",
            )
        ],
    )
    report = process_export(storage.report_path)
    assert report.counters.flag_counts["has_email"] == 1
    assert report.counters.mask_counts == {
        "emails": 2,
        "urls": 1,
        "mentions": 1,
        "phone_candidates": 1,
    }
    assert_saved(report)


def test_filters_use_full_duplicate_groups_and_count_languages_and_reasons(tmp_path):
    spam = "Подписывайтесь на мой канал, там много интересного"
    comments = [
        comment("spam-1", spam),
        comment("spam-2", spam),
        comment("spam-3", spam),
        comment("ru", "Спасибо автору, очень полезное и интересное видео"),
        comment("en", "Thanks for the video, it was really helpful"),
        comment("de", "Danke für das Video, es war wirklich hilfreich"),
        comment("short", "НЕ СОГЛАСЕН!!!"),
        comment("link", "смотри https://example.com"),
        comment("emoji", "😀😀😀"),
        comment("uk", "Дякую автору, дуже корисне та цікаве відео"),
    ]
    storage = source(tmp_path, comments)

    report = process_export(storage.report_path)

    rows = {row.comment_id: row for row in prepared(report)}
    assert report.status == RunStatus.COMPLETED
    assert {rows[f"spam-{n}"].topic_exclusion_reason for n in (1, 2, 3)} == {
        "copypasta"
    }
    assert rows["spam-1"].spam_status == "spam"
    assert rows["ru"].language == "ru"
    assert rows["en"].language == "en"
    assert rows["de"].language == "de"
    assert rows["uk"].topic_exclusion_reason == "unsupported_language"
    assert rows["short"].topic_exclusion_reason == "too_short_for_topics"
    assert rows["short"].sentiment_decision == "included"
    counters = report.counters
    assert rows["emoji"].sentiment_decision == "included"
    assert rows["emoji"].language is None
    assert counters.topic_included == 3
    assert counters.sentiment_included == 5
    assert counters.topic_exclusions == {
        "copypasta": 3,
        "too_short_for_topics": 1,
        "link_spam": 1,
        "emoji_only": 1,
        "unsupported_language": 1,
    }
    assert counters.language_counts == {"ru": 2, "en": 1, "de": 1, "uk": 1}
    assert_saved(report)
