import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from youtube_analytics.analysis.adapters import (
    SentimentAnalyzer,
    create_sentiment_analyzer,
)
from youtube_analytics.analysis.models import (
    SentimentCounters,
    SentimentIssue,
    SentimentRecord,
    SentimentReport,
    SentimentSource,
    comment_scope,
    language_group,
)
from youtube_analytics.analysis.selection import default_model
from youtube_analytics.errors import ParserError, StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import RunStatus
from youtube_analytics.preprocessing.models import (
    PreparedComment,
    PreprocessingReport,
)
from youtube_analytics.preprocessing.sources.base import FileState, file_state

CHUNK_SIZE = 256


class SentimentSourceError(ParserError):
    def __init__(self, code: str, line_number: int | None = None) -> None:
        self.issue = SentimentIssue(stage="source", code=code, line_number=line_number)
        messages = {
            "invalid_preprocessing_report": "Не удалось прочитать preprocessing_report.json. Если он создан другой версией программы, повторите process-export",
            "invalid_prepared_record": "Некорректная запись prepared_comments.jsonl",
            "source_changed": "Файлы предобработки изменились во время анализа",
        }
        message = messages[code]
        if line_number is not None:
            message = f"{message}. Строка: {line_number}"
        super().__init__(message)


@dataclass(frozen=True)
class SentimentProgress:
    records: int
    total: int


@dataclass(frozen=True)
class _Source:
    report: PreprocessingReport
    source: SentimentSource
    report_state: FileState
    comments_state: FileState

    def verify_unchanged(self) -> None:
        if (
            file_state(self.source.preprocessing_report, "source_changed")
            != self.report_state
            or file_state(self.source.prepared_comments, "source_changed")
            != self.comments_state
        ):
            raise SentimentSourceError("source_changed") from None

    def iter_records(self) -> Iterator[tuple[int, PreparedComment]]:
        self.verify_unchanged()
        try:
            with self.source.prepared_comments.open("rb") as journal:
                for number, line in enumerate(journal, start=1):
                    try:
                        if not line.endswith(b"\n"):
                            raise ValueError
                        yield number, PreparedComment.model_validate_json(line)
                    except (ValidationError, ValueError):
                        raise SentimentSourceError(
                            "invalid_prepared_record", number
                        ) from None
        except OSError:
            raise SentimentSourceError("invalid_prepared_record") from None
        self.verify_unchanged()


def _open_source(report_path: Path) -> _Source:
    try:
        report_path = Path(report_path).resolve(strict=True)
        report_state = file_state(report_path, "source_changed")
        report = PreprocessingReport.model_validate_json(
            report_path.read_text(encoding="utf-8")
        )
        comments_path = (report_path.parent / "prepared_comments.jsonl").resolve(
            strict=True
        )
        comments_state = file_state(comments_path, "source_changed")
    except (OSError, UnicodeError, ValidationError, ParserError, RuntimeError):
        raise SentimentSourceError("invalid_preprocessing_report") from None
    if report.status == RunStatus.RUNNING:
        raise SentimentSourceError("invalid_preprocessing_report") from None
    return _Source(
        report=report,
        source=SentimentSource(
            preprocessing_report=report_path,
            prepared_comments=comments_path,
            processing_id=report.processing_id,
            source_run_id=report.source.run_id,
            source_type=report.source.source_type,
            preprocessing_status=report.status,
        ),
        report_state=report_state,
        comments_state=comments_state,
    )


class _Storage:
    def __init__(self, root: Path) -> None:
        started = datetime.now(UTC)
        self.analysis_id = (
            f"sent_{started.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:12]}"
        )
        self.started_at = started
        self.directory = root / self.analysis_id
        self.working = root / f".{self.analysis_id}.tmp"
        try:
            root.mkdir(parents=True, exist_ok=True)
            self.working.mkdir(mode=0o700)
            self.journal = (self.working / "sentiment.jsonl").open(
                "w", encoding="utf-8", newline="\n"
            )
        except OSError:
            self.abort()
            raise StorageError("Не удалось создать папку анализа тональности") from None

    @property
    def files(self) -> dict[str, Path]:
        return {
            "sentiment": self.directory / "sentiment.jsonl",
            "report": self.directory / "sentiment_report.json",
        }

    def append(self, records: list[SentimentRecord]) -> None:
        position = self.journal.tell()
        try:
            self.journal.write(
                "".join(record.model_dump_json() + "\n" for record in records)
            )
            self.journal.flush()
        except OSError:
            with suppress(OSError):
                self.journal.seek(position)
                self.journal.truncate()
            raise StorageError("Не удалось сохранить результаты тональности") from None

    def reset(self) -> None:
        self.journal.seek(0)
        self.journal.truncate()
        self.journal.flush()

    def publish(self, report: SentimentReport) -> SentimentReport:
        try:
            self.journal.flush()
            os.fsync(self.journal.fileno())
            self.journal.close()
            with (self.working / "sentiment_report.json").open(
                "w", encoding="utf-8"
            ) as target:
                target.write(report.model_dump_json(indent=2) + "\n")
                target.flush()
                os.fsync(target.fileno())
            self.working.rename(self.directory)
        except OSError:
            raise StorageError("Не удалось завершить запись анализа") from None
        return report

    def abort(self) -> None:
        journal = getattr(self, "journal", None)
        if journal is not None and not journal.closed:
            with suppress(OSError):
                journal.close()
        if self.working.exists():
            with suppress(OSError):
                shutil.rmtree(self.working)


def analyze_sentiment(
    report_path: Path,
    *,
    analyzer: SentimentAnalyzer | None = None,
    model: str | None = None,
    chunk_size: int = CHUNK_SIZE,
    on_progress: Callable[[SentimentProgress], None] | None = None,
) -> SentimentReport:
    source = _open_source(report_path)
    if analyzer is None:
        analyzer = create_sentiment_analyzer(model or default_model())
    model_id = analyzer.model_id
    with defer_interrupt(raise_after=False) as setup:
        storage = _Storage(source.source.preprocessing_report.parent / "sentiment")
    total = source.report.counters.output_records
    counts = {"input": 0, "eligible": 0, "skipped": 0, "unsupported": 0, "analyzed": 0}
    languages = getattr(analyzer, "languages", None)
    labels: defaultdict[str, Counter] = defaultdict(Counter)
    scopes: defaultdict[str, Counter] = defaultdict(Counter)
    errors: list[SentimentIssue] = []
    interrupted = setup.requested
    input_complete = False

    def discard() -> None:
        storage.reset()
        for name in counts:
            counts[name] = 0
        labels.clear()
        scopes.clear()

    def flush(pending: list[PreparedComment]) -> None:
        predictions = analyzer.predict(
            [item.masked_text for item in pending],
            [item.language for item in pending],
        )
        if len(predictions) != len(pending):
            raise ValueError("Модель вернула не то число результатов")
        records = [
            SentimentRecord(
                source_type=item.source_type,
                source_run_id=item.source_run_id,
                processing_id=source.source.processing_id,
                comment_id=item.comment_id,
                video_id=item.video_id,
                parent_id=item.parent_id,
                published_at=item.published_at,
                language=item.language,
                scope=comment_scope(
                    item.parent_id, "has_mention" in item.quality_flags
                ),
                dataset_label=item.dataset_label,
                label=prediction.label,
                scores=prediction.scores,
                model_id=model_id,
            )
            for item, prediction in zip(pending, predictions, strict=True)
        ]
        with defer_interrupt():
            storage.append(records)
            counts["analyzed"] += len(records)
            for record in records:
                labels[language_group(record.language)][record.label] += 1
                scopes[record.scope][record.label] += 1

    try:
        try:
            if interrupted:
                raise KeyboardInterrupt
            pending: list[PreparedComment] = []
            for number, item in source.iter_records():
                counts["input"] += 1
                if item.sentiment_decision != "included":
                    counts["skipped"] += 1
                elif languages is not None and item.language not in languages:
                    counts["unsupported"] += 1
                else:
                    counts["eligible"] += 1
                    pending.append(item)
                if len(pending) >= chunk_size:
                    flush(pending)
                    pending = []
                if on_progress is not None:
                    on_progress(SentimentProgress(number, total))
            if pending:
                flush(pending)
            source.verify_unchanged()
            input_complete = True
        except SentimentSourceError as error:
            errors.append(error.issue)
            discard()
        except KeyboardInterrupt:
            interrupted = True
        except StorageError:
            errors.append(SentimentIssue(stage="storage", code="output_write_failed"))
        except RecursionError:
            raise
        except (
            ArithmeticError,
            AttributeError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            errors.append(SentimentIssue(stage="model", code="model_failed"))

        if interrupted:
            status = RunStatus.INTERRUPTED
        elif (
            not errors
            and input_complete
            and source.source.preprocessing_status == RunStatus.COMPLETED
        ):
            status = RunStatus.COMPLETED
        elif counts["analyzed"] or input_complete:
            status = RunStatus.PARTIAL
        else:
            status = RunStatus.FAILED
        report = SentimentReport(
            analysis_id=storage.analysis_id,
            source=source.source,
            adapter_id=analyzer.adapter_id,
            model_id=model_id,
            started_at=storage.started_at,
            finished_at=datetime.now(UTC),
            status=status,
            input_complete=input_complete,
            retention=source.report.retention,
            counters=SentimentCounters(
                input_records=counts["input"],
                eligible_records=counts["eligible"],
                skipped_records=counts["skipped"],
                unsupported_records=counts["unsupported"],
                analyzed_records=counts["analyzed"],
                label_counts={key: dict(value) for key, value in labels.items()},
                scope_counts={key: dict(value) for key, value in scopes.items()},
            ),
            files=storage.files,
            errors=tuple(errors),
        )
        with defer_interrupt(raise_after=False):
            return storage.publish(report)
    finally:
        with defer_interrupt(raise_after=False):
            storage.abort()
