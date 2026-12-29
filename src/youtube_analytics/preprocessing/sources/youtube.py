import html
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from pydantic import TypeAdapter, ValidationError

from youtube_analytics.models import CommentRecord, RunReport, VideoRecord
from youtube_analytics.preprocessing.models import PreprocessingSource
from youtube_analytics.preprocessing.ownership import managed_output_dir
from youtube_analytics.preprocessing.sources.base import (
    FileState,
    SourceReadError,
    SourceRecord,
    file_state,
    register_source,
    source_path,
)

VIDEOS = TypeAdapter(list[VideoRecord])
MAX_TITLES_FILE = 10 * 1024 * 1024


@dataclass(frozen=True)
class CommentSource:
    source_type: ClassVar[str] = "youtube"
    source: PreprocessingSource
    _report_state: FileState
    _comments_state: FileState

    def verify_unchanged(self) -> None:
        if (
            file_state(self.source.report_path, "source_changed") != self._report_state
            or file_state(self.source.comments_path, "source_changed")
            != self._comments_state
        ):
            raise SourceReadError("source_changed") from None

    def iter_comments(self) -> Iterator[CommentRecord]:
        self.verify_unchanged()
        count = 0
        try:
            with self.source.comments_path.open("rb") as journal:
                if (
                    FileState.from_stat(os.fstat(journal.fileno()), "source_changed")
                    != self._comments_state
                ):
                    raise SourceReadError("source_changed") from None
                for number, line in enumerate(journal, start=1):
                    if not line.endswith(b"\n"):
                        self.verify_unchanged()
                        raise SourceReadError("invalid_source_record", number) from None
                    try:
                        comment = CommentRecord.model_validate_json(line)
                    except ValidationError:
                        self.verify_unchanged()
                        raise SourceReadError("invalid_source_record", number) from None
                    count += 1
                    if count > self.source.saved_comments:
                        self.verify_unchanged()
                        raise SourceReadError("source_count_mismatch", number) from None
                    yield comment
                if (
                    FileState.from_stat(os.fstat(journal.fileno()), "source_changed")
                    != self._comments_state
                ):
                    raise SourceReadError("source_changed") from None
        except OSError:
            raise SourceReadError("invalid_source_record") from None
        self.verify_unchanged()
        if count != self.source.saved_comments:
            raise SourceReadError("source_count_mismatch") from None

    def titles(self) -> tuple[str, ...]:
        path = self.source.comments_path.parent / "videos.json"
        try:
            if path.is_symlink() or path.stat().st_size > MAX_TITLES_FILE:
                return ()
            videos = VIDEOS.validate_json(path.read_bytes())
        except (OSError, ValidationError):
            return ()
        return tuple(html.unescape(video.title) for video in videos)

    def iter_records(self) -> Iterator[SourceRecord]:
        for comment in self.iter_comments():
            yield SourceRecord(
                record_id=comment.comment_id,
                group_id=comment.video_id,
                parent_id=comment.parent_id,
                text=comment.text,
                published_at=comment.published_at,
                updated_at=comment.updated_at,
                collected_at=comment.collected_at,
            )

    def output_dir(self, requested: Path | None) -> Path:
        return managed_output_dir(self.source, requested)


@register_source("youtube")
def open_comment_source(
    report_path: Path, comments_path: Path | None = None
) -> CommentSource:
    report_path = source_path(report_path, "invalid_source_report")
    report_state = file_state(report_path, "invalid_source_report")
    try:
        report = RunReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        comments_path = (
            report_path.parent / "comments.jsonl"
            if comments_path is None
            else comments_path
        )
        comments_path = source_path(comments_path, "invalid_source_record")
        source = PreprocessingSource.from_report(report, report_path, comments_path)
        _ = source.effective_retention
    except (OSError, UnicodeError, ValidationError, OverflowError):
        raise SourceReadError("invalid_source_report") from None
    reader = CommentSource(
        source=source,
        _report_state=report_state,
        _comments_state=file_state(comments_path, "invalid_source_record"),
    )
    reader.verify_unchanged()
    return reader
