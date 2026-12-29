import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from youtube_analytics.errors import StorageError
from youtube_analytics.interrupts import defer_interrupt
from youtube_analytics.models import RunStatus
from youtube_analytics.preprocessing.adapters import (
    LinguisticAnalyzer,
    LinguisticResult,
)
from youtube_analytics.preprocessing.index import CommentIndex
from youtube_analytics.preprocessing.models import (
    PreprocessingCounters,
    PreprocessingIssue,
    PreprocessingReport,
    PreprocessingSettings,
)
from youtube_analytics.preprocessing.names import PublicNameRules, TitleWords
from youtube_analytics.preprocessing.records import (
    language_detector,
    linguistic_analyzer,
    prepare_record,
    public_names,
)
from youtube_analytics.preprocessing.sources.base import SourceAdapter, SourceReadError
from youtube_analytics.preprocessing.sources.youtube import open_comment_source
from youtube_analytics.preprocessing.storage import PreparedStorage


class CachedAnalyzer:
    def __init__(self, inner: LinguisticAnalyzer, index: CommentIndex) -> None:
        self.inner = inner
        self.index = index
        self.adapter_id = inner.adapter_id
        self.last: tuple[str, LinguisticResult] | None = None

    def analyze(self, text: str, language: str | None) -> LinguisticResult:
        if language is None:
            return self.inner.analyze(text, language)
        cached = self.index.cached_analysis(text, language)
        if cached is None:
            result = self.inner.analyze(text, language)
            self.index.store_analysis(text, language, result.model_dump_json())
        else:
            result = LinguisticResult.model_validate_json(cached)
        self.last = (language, result)
        return result


@dataclass(frozen=True)
class PreprocessingProgress:
    phase: str
    records: int
    total: int


def process_export(
    report_path: Path,
    comments_path: Path | None = None,
    *,
    output_dir: Path | None = None,
    settings: PreprocessingSettings | None = None,
    on_progress: Callable[[PreprocessingProgress], None] | None = None,
) -> PreprocessingReport:
    return process_source(
        open_comment_source(report_path, comments_path),
        output_dir=output_dir,
        settings=settings,
        on_progress=on_progress,
    )


def process_source(
    reader: SourceAdapter,
    *,
    output_dir: Path | None = None,
    settings: PreprocessingSettings | None = None,
    on_progress: Callable[[PreprocessingProgress], None] | None = None,
) -> PreprocessingReport:
    settings = PreprocessingSettings() if settings is None else settings
    detector = language_detector(settings)
    analyzer = linguistic_analyzer(settings)
    output_dir = reader.output_dir(output_dir)
    with defer_interrupt(raise_after=False) as setup:
        storage = PreparedStorage(output_dir)
    counts = {
        name: 0
        for name in PreprocessingCounters.model_fields
        if not name.endswith(("_counts", "_exclusions"))
    }
    flags = Counter()
    masks = Counter()
    public_rules = Counter()
    languages = Counter()
    topic_exclusions = Counter()
    sentiment_exclusions = Counter()
    errors = []
    input_complete = False
    interrupted = setup.requested
    discarded = False
    index = None

    def discard() -> None:
        nonlocal input_complete, discarded
        storage.reset()
        for name in counts:
            counts[name] = 0
        for counter in (
            flags,
            masks,
            public_rules,
            languages,
            topic_exclusions,
            sentiment_exclusions,
        ):
            counter.clear()
        input_complete = False
        discarded = True

    def progress(phase: str, number: int) -> None:
        if on_progress is not None:
            on_progress(
                PreprocessingProgress(phase, number, reader.source.saved_comments)
            )

    try:
        try:
            if interrupted:
                raise KeyboardInterrupt
            public = PublicNameRules(
                public_names(settings.public_names),
                TitleWords(reader.titles()) if settings.title_names else None,
            )
            index = CommentIndex(storage.index_dir / "index.sqlite3")
            progress("index", 0)
            for number, record in enumerate(reader.iter_records(), start=1):
                index.add(record, number)
                progress("index", number)
            index.finalize()
            if settings.frequent_names_min_comments:
                analyzer = CachedAnalyzer(analyzer, index)
                progress("names", 0)
                for number, record in enumerate(reader.iter_records(), start=1):
                    first, _, group, group_size = index.context(record, number)
                    if first:
                        analyzer.last = None
                        prepared = prepare_record(
                            record,
                            reader.source.run_id,
                            settings,
                            duplicate_group_size=group_size,
                            source_type=reader.source.source_type,
                            detector=detector,
                            analyzer=analyzer,
                            public=PublicNameRules(public_names(())),
                        )
                        if analyzer.last is not None and prepared.masked_text:
                            language, result = analyzer.last
                            for name in result.names:
                                if name.key:
                                    index.add_name(
                                        language,
                                        name.key,
                                        prepared.masked_text,
                                        record.group_id,
                                    )
                    progress("names", number)
                public = PublicNameRules(
                    public.listed,
                    public.titles,
                    index.frequent_names(
                        settings.frequent_names_min_comments,
                        settings.frequent_names_min_videos,
                    ),
                )
            progress("preparation", 0)
            for number, record in enumerate(reader.iter_records(), start=1):
                first, parent_present, group, group_size = index.context(record, number)
                if not first:
                    with defer_interrupt():
                        counts["input_records"] += 1
                        counts["duplicate_ids"] += 1
                    progress("preparation", number)
                    continue
                prepared = prepare_record(
                    record,
                    reader.source.run_id,
                    settings,
                    parent_in_corpus=parent_present,
                    duplicate_group_id=group,
                    duplicate_group_size=group_size,
                    source_type=reader.source.source_type,
                    detector=detector,
                    analyzer=analyzer,
                    public=public,
                )
                with defer_interrupt():
                    index.begin_record()
                    try:
                        index.emit(record.record_id)
                        storage.append(prepared)
                    except (StorageError, sqlite3.Error):
                        index.finish_record(rollback=True)
                        raise
                    index.finish_record()
                    counts["input_records"] += 1
                    counts["output_records"] += 1
                    if prepared.status == "processing_error":
                        counts["processing_errors"] += 1
                    else:
                        counts["prepared_records"] += 1
                        counts["excluded_records"] += int(
                            prepared.topic_exclusion_reason == "empty_text"
                        )
                        flags.update(prepared.quality_flags)
                        if prepared.language is not None:
                            languages[prepared.language] += 1
                        if prepared.topic_exclusion_reason is None:
                            counts["topic_included"] += 1
                        else:
                            topic_exclusions[prepared.topic_exclusion_reason] += 1
                        if prepared.sentiment_exclusion_reason is None:
                            counts["sentiment_included"] += 1
                        else:
                            sentiment_exclusions[
                                prepared.sentiment_exclusion_reason
                            ] += 1
                        masks.update(
                            {
                                name: getattr(prepared.features, name)
                                for name in (
                                    "urls",
                                    "emails",
                                    "phone_candidates",
                                    "mentions",
                                )
                                if getattr(prepared.features, name)
                            }
                        )
                        if prepared.masked_persons:
                            masks["persons"] += prepared.masked_persons
                        counts["public_names"] += prepared.public_names
                        public_rules.update(prepared.public_name_rules)
                    if parent_present is not None:
                        counts[
                            "replies_with_parent"
                            if parent_present
                            else "replies_without_parent"
                        ] += 1
                progress("preparation", number)
            input_complete = True
        except SourceReadError as error:
            errors.append(error.issue)
            discard()
        except KeyboardInterrupt:
            interrupted = True
        except sqlite3.Error:
            errors.append(
                PreprocessingIssue(stage="storage", code="output_write_failed")
            )
            discard()
        except (StorageError, OSError):
            errors.append(
                PreprocessingIssue(stage="storage", code="output_write_failed")
            )
            if not storage.safe:
                discard()
        except RecursionError:
            raise
        except (
            ArithmeticError,
            AttributeError,
            LookupError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            errors.append(
                PreprocessingIssue(stage="preparation", code="preparation_failed")
            )
            discard()
        finally:
            with defer_interrupt(raise_after=False) as cleanup:
                try:
                    if index is not None and not discarded:
                        groups, duplicates = index.group_counts()
                        counts["duplicate_text_groups"] = groups
                        counts["duplicate_text_records"] = duplicates
                except sqlite3.Error:
                    errors.append(
                        PreprocessingIssue(stage="storage", code="output_write_failed")
                    )
                    discard()
                finally:
                    if index is not None:
                        index.close()
                    storage.remove_index()
            interrupted = interrupted or cleanup.requested

        if interrupted:
            status = RunStatus.INTERRUPTED
        elif (
            not errors
            and not counts["processing_errors"]
            and not counts["duplicate_ids"]
            and reader.source.status == RunStatus.COMPLETED
            and not reader.source.data_errors
            and input_complete
        ):
            status = RunStatus.COMPLETED
        else:
            status = (
                RunStatus.PARTIAL
                if counts["output_records"] or input_complete
                else RunStatus.FAILED
            )

        report = PreprocessingReport(
            processing_id=storage.processing_id,
            source=reader.source,
            settings=settings,
            config_hash=settings.config_hash,
            started_at=storage.started_at,
            finished_at=datetime.now(UTC),
            status=status,
            input_complete=input_complete,
            retention=reader.source.effective_retention,
            counters=PreprocessingCounters.model_validate(
                counts
                | {
                    "flag_counts": dict(flags),
                    "mask_counts": dict(masks),
                    "public_name_rules": dict(public_rules),
                    "language_counts": dict(languages),
                    "topic_exclusions": dict(topic_exclusions),
                    "sentiment_exclusions": dict(sentiment_exclusions),
                }
            ),
            files=storage.files,
            errors=tuple(errors),
        )
        try:
            return storage.publish(
                report,
                before_publish=None
                if any(error.stage == "source" for error in errors)
                else reader.verify_unchanged,
            )
        except SourceReadError as error:
            discard()
            report = PreprocessingReport.model_validate(
                report.model_dump()
                | {
                    "status": RunStatus.FAILED,
                    "input_complete": False,
                    "counters": PreprocessingCounters(),
                    "errors": (*report.errors, error.issue),
                }
            )
            return storage.publish(report)
    except (OSError, sqlite3.Error):
        raise StorageError("Не удалось завершить файловую предобработку") from None
    finally:
        with defer_interrupt(raise_after=False):
            storage.abort()
