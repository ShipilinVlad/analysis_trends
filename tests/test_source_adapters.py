from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from youtube_analytics.errors import ParserError
from youtube_analytics.models import (
    CollectionSettings,
    CommentRecord,
    RunReport,
    RunStatus,
)
from youtube_analytics.preprocessing import (
    PreparedComment,
    PreprocessingSource,
    SourceAdapter,
    SourceRecord,
    open_comment_source,
    open_source,
    process_source,
    register_source,
    source_types,
)
from youtube_analytics.preprocessing.sources import base
from youtube_analytics.storage import RunStorage

TIMESTAMP = datetime(2026, 11, 11, tzinfo=UTC)


def comment(identifier, text, parent_id=None):
    return CommentRecord(
        comment_id=identifier,
        video_id="video",
        parent_id=parent_id,
        text=text,
        published_at=TIMESTAMP,
        updated_at=TIMESTAMP,
        collected_at=TIMESTAMP,
    )


def youtube_run(root, comments):
    storage = RunStorage.create(CollectionSettings(output_dir=root))
    storage.append_comments(comments)
    storage.write_report(
        RunReport.model_validate(
            storage.report.model_dump()
            | {
                "status": RunStatus.COMPLETED,
                "finished_at": storage.report.started_at + timedelta(seconds=1),
            }
        )
    )
    return storage


class MemorySource:
    source_type = "memory"

    def __init__(
        self,
        root: Path,
        records: list[SourceRecord],
        source_type: str = "youtube",
        titles: tuple[str, ...] = (),
    ) -> None:
        self.records = records
        self.video_titles = titles
        self.root = root
        dataset = source_type != "youtube"
        self.source = PreprocessingSource(
            source_type=source_type,
            run_id="memory",
            report_path=None if dataset else root / "report.json",
            report_schema_version=None if dataset else 2,
            comments_path=root / "records.jsonl",
            status=RunStatus.COMPLETED,
            started_at=TIMESTAMP,
            finished_at=TIMESTAMP,
            saved_comments=len(records),
            invalid_records=0,
            data_errors=False,
        )

    def iter_records(self) -> Iterator[SourceRecord]:
        yield from self.records

    def titles(self) -> tuple[str, ...]:
        return self.video_titles

    def verify_unchanged(self) -> None:
        return None

    def output_dir(self, requested: Path | None) -> Path:
        return self.root / "preprocessing" if requested is None else requested


def test_youtube_source_is_registered_and_matches_adapter_protocol(tmp_path):
    storage = youtube_run(tmp_path, [comment("parent", "Привет")])

    adapter = open_source("youtube", report_path=storage.report_path)

    assert "youtube" in source_types()
    assert isinstance(adapter, SourceAdapter)
    assert adapter.source_type == "youtube"
    assert adapter.source.run_id == storage.report.run_id


def test_youtube_records_keep_identity_dates_and_hierarchy(tmp_path):
    comments = [comment("parent", "Текст"), comment("reply", "Ответ", "parent")]
    storage = youtube_run(tmp_path, comments)

    records = list(open_comment_source(storage.report_path).iter_records())

    assert [record.record_id for record in records] == ["parent", "reply"]
    assert {record.group_id for record in records} == {"video"}
    assert records[1].parent_id == "parent"
    assert records[0].text == "Текст"
    assert records[0].published_at == TIMESTAMP
    assert records[0].updated_at == TIMESTAMP
    assert records[0].collected_at == TIMESTAMP
    assert records[0].label is None


def test_youtube_output_stays_inside_source_run(tmp_path):
    storage = youtube_run(tmp_path, [comment("parent", "Текст")])
    adapter = open_comment_source(storage.report_path)

    assert adapter.output_dir(None) == storage.directory.resolve() / "preprocessing"
    with pytest.raises(ParserError):
        adapter.output_dir(tmp_path / "elsewhere")


def test_unknown_source_type_is_reported():
    with pytest.raises(ParserError, match="Неизвестный тип источника"):
        open_source("telegram")


def test_registry_rejects_duplicate_source_type(monkeypatch):
    monkeypatch.setattr(base, "_OPENERS", {})
    register_source("custom")(lambda: None)

    with pytest.raises(ValueError):
        register_source("custom")(lambda: None)


def test_registered_opener_receives_options(monkeypatch, tmp_path):
    monkeypatch.setattr(base, "_OPENERS", {})
    adapter = MemorySource(tmp_path, [])
    received = {}

    @register_source("memory")
    def open_memory(**options):
        received.update(options)
        return adapter

    assert open_source("memory", path=tmp_path) is adapter
    assert received == {"path": tmp_path}
    assert source_types() == ("memory",)


@pytest.mark.parametrize(
    "changes",
    [
        {"record_id": ""},
        {"record_id": "id with space"},
        {"group_id": "group/1"},
        {"text": None},
        {"published_at": datetime(2026, 11, 11)},
        {"extra": "field"},
    ],
)
def test_source_record_rejects_invalid_values(changes):
    with pytest.raises(ValidationError):
        SourceRecord.model_validate(
            {"record_id": "id", "group_id": "group", "text": "Текст"} | changes
        )


def test_optional_source_fields_default_to_none():
    record = SourceRecord(record_id="id", group_id="group", text="Текст")

    assert record.parent_id is None
    assert record.published_at is None
    assert record.updated_at is None
    assert record.collected_at is None
    assert record.label is None


def test_pipeline_accepts_any_adapter(tmp_path):
    records = [
        SourceRecord(
            record_id=identifier,
            group_id="group",
            parent_id=parent,
            text=text,
            published_at=TIMESTAMP,
            updated_at=TIMESTAMP,
            collected_at=TIMESTAMP,
        )
        for identifier, parent, text in (
            ("first", None, "Повтор"),
            ("second", "first", "Повтор"),
            ("third", "missing", "Другой текст"),
        )
    ]

    report = process_source(MemorySource(tmp_path, records))

    assert report.status == RunStatus.COMPLETED
    assert report.counters.input_records == 3
    assert report.counters.duplicate_text_groups == 1
    assert report.counters.replies_with_parent == 1
    assert report.counters.replies_without_parent == 1
    prepared = [
        PreparedComment.model_validate_json(line)
        for line in report.files["prepared_comments"].read_text().splitlines()
    ]
    assert [item.comment_id for item in prepared] == ["first", "second", "third"]
    assert prepared[0].duplicate_group_id == prepared[1].duplicate_group_id
    assert report.files["prepared_comments"].is_relative_to(tmp_path / "preprocessing")
