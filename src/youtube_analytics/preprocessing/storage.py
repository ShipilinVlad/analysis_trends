import os
import shutil
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from youtube_analytics.errors import StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import RunStatus
from youtube_analytics.preprocessing.models import PreparedComment, PreprocessingReport
from youtube_analytics.settings import resolve_output_dir


class PreparedStorage:
    def __init__(self, output_dir: Path) -> None:
        started = datetime.now(UTC)
        self.processing_id = (
            f"prep_{started.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:12]}"
        )
        self.started_at = started
        root = resolve_output_dir(output_dir)
        self.directory = root / self.processing_id
        self.working = root / f".{self.processing_id}.tmp"
        self.index_dir = self.working / ".index"
        self.journal: TextIO | None = None
        self._owned = False
        self.safe = True
        try:
            root.mkdir(parents=True, exist_ok=True)
            self.working.mkdir(mode=0o700)
            self._owned = True
            self.index_dir.mkdir(mode=0o700)
            self.journal = (self.working / "prepared_comments.jsonl").open(
                "w+", encoding="utf-8", newline="\n"
            )
        except OSError:
            self.abort()
            raise StorageError("Не удалось создать папку предобработки") from None

    @property
    def files(self) -> dict[str, Path]:
        return {
            "prepared_comments": self.directory / "prepared_comments.jsonl",
            "report": self.directory / "preprocessing_report.json",
        }

    def append(self, comment: PreparedComment) -> None:
        position = self.journal.tell()
        try:
            self.journal.write(comment.model_dump_json() + "\n")
            self.journal.flush()
        except OSError:
            try:
                self.journal.seek(position)
                self.journal.truncate()
                self.journal.flush()
            except OSError:
                self.safe = False
            raise StorageError("Не удалось сохранить подготовленную запись") from None

    def reset(self) -> None:
        try:
            if self.journal is None:
                self.journal = (self.working / "prepared_comments.jsonl").open(
                    "w+", encoding="utf-8", newline="\n"
                )
            self.journal.seek(0)
            self.journal.truncate()
            self.journal.flush()
            self.safe = True
        except OSError:
            self.safe = False
            raise StorageError("Не удалось очистить незавершённый результат") from None

    def remove_index(self) -> None:
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)

    def publish(
        self,
        report: PreprocessingReport,
        before_publish: Callable[[], None] | None = None,
    ) -> PreprocessingReport:
        if not self.safe:
            raise StorageError("Незавершённый файл результата нельзя опубликовать")
        try:
            with defer_interrupt(raise_after=False) as interruption:
                self.journal.flush()
                os.fsync(self.journal.fileno())
                self.journal.close()
                self.journal = None
                report_path = self.working / "preprocessing_report.json"
                with report_path.open("w", encoding="utf-8") as target:
                    target.write(report.model_dump_json(indent=2) + "\n")
                    target.flush()
                    os.fsync(target.fileno())
                if self.directory.exists() or self.index_dir.exists():
                    raise StorageError(
                        "Папка результата уже существует или индекс не удалён"
                    )
                if before_publish is not None:
                    before_publish()
                self.working.rename(self.directory)
            if interruption.requested:
                report = PreprocessingReport.model_validate(
                    report.model_dump()
                    | {
                        "status": RunStatus.INTERRUPTED,
                        "finished_at": datetime.now(UTC),
                    }
                )
                with defer_interrupt(raise_after=False):
                    temporary = self.directory / ".report.tmp"
                    with temporary.open("w", encoding="utf-8") as target:
                        target.write(report.model_dump_json(indent=2) + "\n")
                        target.flush()
                        os.fsync(target.fileno())
                    temporary.replace(self.directory / "preprocessing_report.json")
        except OSError:
            raise StorageError("Не удалось завершить запись предобработки") from None
        return report

    def abort(self) -> None:
        if self.journal is not None:
            with suppress(OSError):
                self.journal.close()
            self.journal = None
        if self._owned and self.working.exists():
            with suppress(OSError):
                shutil.rmtree(self.working)
