import csv
import os
from collections.abc import Iterator, Sequence
from contextlib import closing, suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import ValidationError

from youtube_analytics.errors import StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import (
    DATA_RETENTION_PERIOD,
    CollectionSettings,
    CommentRecord,
    InvalidRecord,
    ItemCounts,
    RetentionInfo,
    RunCounters,
    RunReport,
    SearchHit,
    VideoRecord,
)
from youtube_analytics.settings import resolve_output_dir


def iter_comments(path: Path) -> Iterator[CommentRecord]:
    try:
        with path.open(encoding="utf-8") as journal:
            for number, line in enumerate(journal, start=1):
                if not line.endswith("\n"):
                    raise StorageError(f"Незавершённая строка журнала: {number}")
                try:
                    yield CommentRecord.model_validate_json(line)
                except ValidationError:
                    raise StorageError(
                        f"Некорректная запись в строке журнала: {number}"
                    ) from None
    except (OSError, UnicodeError):
        raise StorageError("Не удалось прочитать журнал комментариев") from None


class RunStorage:
    def __init__(self, directory: Path, report: RunReport) -> None:
        self.directory = directory
        self.report_path = directory / "report.json"
        self.journal_path = directory / "comments.jsonl"
        self.invalid_path = directory / "invalid_records.jsonl"
        self._report = report

    @property
    def report(self) -> RunReport:
        return self._report

    @classmethod
    def create(cls, settings: CollectionSettings) -> "RunStorage":
        output_dir = resolve_output_dir(settings.output_dir)
        started_at = datetime.now(UTC)
        run_id = f"{started_at.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:12]}"
        directory = output_dir / run_id
        report = RunReport(
            run_id=run_id,
            started_at=started_at,
            settings=settings,
            retention=RetentionInfo(
                data_refreshed_at=started_at,
                review_due_at=started_at + DATA_RETENTION_PERIOD,
            ),
            files={
                "report": directory / "report.json",
                "comments_journal": directory / "comments.jsonl",
                "invalid_records": directory / "invalid_records.jsonl",
            },
        )
        storage = cls(directory, report)
        try:
            directory.mkdir(parents=True)
            storage.journal_path.touch(exist_ok=False)
            storage.invalid_path.touch(exist_ok=False)
        except OSError:
            raise StorageError("Не удалось создать папку запуска и журнал") from None
        storage.write_report(report)
        return storage

    @defer_interrupt()
    def write_report(self, report: RunReport) -> None:
        try:
            validated = RunReport.model_validate(report.model_dump())
        except ValidationError:
            raise StorageError("Некорректный отчёт запуска") from None
        if validated.run_id != self._report.run_id:
            raise StorageError("Отчёт относится к другому запуску")
        if validated.retention != self._report.retention:
            raise StorageError(
                "Срок хранения нельзя изменять без обновления данных через API"
            )
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                prefix=".report.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(validated.model_dump_json(indent=2) + "\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            temporary_path.replace(self.report_path)
        except OSError:
            raise StorageError("Не удалось сохранить отчёт запуска") from None
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)
        self._report = validated

    @defer_interrupt()
    def append_comments(self, comments: Sequence[CommentRecord]) -> None:
        if not comments:
            return
        payload = "".join(comment.model_dump_json() + "\n" for comment in comments)
        self._append_jsonl(self.journal_path, payload)
        parents = sum(comment.parent_id is None for comment in comments)
        self._record_counts(parents=parents, replies=len(comments) - parents)

    @defer_interrupt()
    def append_invalid_records(self, records: Sequence[InvalidRecord]) -> None:
        if not records:
            return
        payload = "".join(record.model_dump_json() + "\n" for record in records)
        self._append_jsonl(self.invalid_path, payload)
        self._record_counts(invalid=len(records))

    def _append_jsonl(self, path: Path, payload: str) -> None:
        try:
            with path.open("r+", encoding="utf-8", newline="\n") as journal:
                journal.seek(0, os.SEEK_END)
                journal.write(payload)
                journal.flush()
                os.fsync(journal.fileno())
        except OSError:
            raise StorageError("Не удалось записать данные в журнал") from None

    def _record_counts(
        self, parents: int = 0, replies: int = 0, invalid: int = 0
    ) -> None:
        previous = self._report.counters.item_counts
        item_counts = ItemCounts.model_validate(
            previous.model_dump()
            | {
                "received_items": previous.received_items + parents + replies + invalid,
                "saved_comments": previous.saved_comments + parents + replies,
                "invalid_records": previous.invalid_records + invalid,
            }
        )
        counters = RunCounters.model_validate(
            self._report.counters.model_dump()
            | {
                "top_level_comments": self._report.counters.top_level_comments
                + parents,
                "replies": self._report.counters.replies + replies,
                "item_counts": item_counts,
            }
        )
        updated = RunReport.model_validate(
            self._report.model_dump()
            | {"counters": counters, "data_errors": bool(item_counts.invalid_records)}
        )
        self.write_report(updated)

    @defer_interrupt()
    def export_json(self) -> Path:
        return self._export_comments("json")

    @defer_interrupt()
    def export_csv(self) -> Path:
        return self._export_comments("csv")

    def export_comments(self) -> Path:
        if self.report.settings.export_format == "csv":
            return self.export_csv()
        return self.export_json()

    def _export_comments(self, export_format: Literal["json", "csv"]) -> Path:
        export_path = self.directory / f"comments.{export_format}"
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=self.directory,
                prefix=".comments.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                if export_format == "json":
                    temporary_file.write("[\n")
                else:
                    writer = csv.DictWriter(
                        temporary_file, fieldnames=tuple(CommentRecord.model_fields)
                    )
                    writer.writeheader()
                first = True
                with closing(iter_comments(self.journal_path)) as comments:
                    for comment in comments:
                        if export_format == "json":
                            if not first:
                                temporary_file.write(",\n")
                            temporary_file.write(comment.model_dump_json())
                        else:
                            writer.writerow(comment.model_dump(mode="json"))
                        first = False
                if export_format == "json":
                    temporary_file.write("\n]\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            temporary_path.replace(export_path)
        except OSError:
            raise StorageError(
                f"Не удалось сохранить {export_format.upper()}-экспорт"
            ) from None
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)
        updated = RunReport.model_validate(
            self._report.model_dump()
            | {
                "files": self._report.files
                | {"comments": export_path, f"comments_{export_format}": export_path}
            }
        )
        self.write_report(updated)
        return export_path

    def write_search_results(
        self, videos: Sequence[VideoRecord], hits: Sequence[SearchHit]
    ) -> None:
        self._write_lists((("videos", videos), ("search_hits", hits)))

    def write_videos(self, videos: Sequence[VideoRecord]) -> None:
        self._write_lists((("videos", videos),))

    @defer_interrupt()
    def _write_lists(
        self, lists: Sequence[tuple[str, Sequence[VideoRecord] | Sequence[SearchHit]]]
    ) -> None:
        paths = {}
        for name, records in lists:
            path = self.directory / f"{name}.json"
            temporary_path = None
            try:
                with NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.directory,
                    prefix=f".{name}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write("[\n")
                    for index, record in enumerate(records):
                        if index:
                            temporary_file.write(",\n")
                        temporary_file.write(record.model_dump_json())
                    temporary_file.write("\n]\n")
                    temporary_file.flush()
                    os.fsync(temporary_file.fileno())
                temporary_path.replace(path)
            except OSError:
                raise StorageError("Не удалось сохранить результаты поиска") from None
            finally:
                if temporary_path is not None:
                    with suppress(OSError):
                        temporary_path.unlink(missing_ok=True)
            paths[name] = path
        self.write_report(
            RunReport.model_validate(
                self.report.model_dump() | {"files": self.report.files | paths}
            )
        )
