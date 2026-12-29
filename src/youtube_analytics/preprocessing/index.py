import sqlite3
from pathlib import Path

from youtube_analytics.preprocessing.rules import _visible, normalize_text
from youtube_analytics.preprocessing.sources.base import SourceReadError, SourceRecord


class CommentIndex:
    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        try:
            self.connection.executescript(
                "PRAGMA cache_size=-2048;"
                "PRAGMA temp_store=FILE;"
                "PRAGMA mmap_size=0;"
                "PRAGMA synchronous=OFF;"
                "CREATE TABLE comments (id TEXT PRIMARY KEY, group_id TEXT NOT NULL,"
                "parent_id TEXT, ordinal INTEGER NOT NULL, text_key TEXT);"
                "CREATE TABLE texts (text_key TEXT PRIMARY KEY, occurrences INTEGER NOT NULL,"
                "first_ordinal INTEGER NOT NULL, group_id TEXT, emitted INTEGER NOT NULL DEFAULT 0);"
                "CREATE TABLE analyses (text TEXT NOT NULL, language TEXT NOT NULL,"
                "result TEXT NOT NULL, PRIMARY KEY (text, language));"
                "CREATE TABLE name_hits (language TEXT NOT NULL, key TEXT NOT NULL,"
                "text TEXT NOT NULL, group_id TEXT NOT NULL,"
                "PRIMARY KEY (language, key, text, group_id));"
            )
        except BaseException:
            self.connection.close()
            raise

    def add(self, record: SourceRecord, ordinal: int) -> None:
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO comments(id, group_id, parent_id, ordinal) VALUES (?, ?, ?, ?)",
            (record.record_id, record.group_id, record.parent_id, ordinal),
        )
        if cursor.rowcount == 0:
            return
        text = normalize_text(record.text)
        if not any(_visible(character) for character in text):
            return
        self.connection.execute(
            "UPDATE comments SET text_key=? WHERE id=?", (text, record.record_id)
        )
        self.connection.execute(
            "INSERT INTO texts(text_key, occurrences, first_ordinal) VALUES (?, 1, ?) "
            "ON CONFLICT(text_key) DO UPDATE SET occurrences=occurrences+1",
            (text, ordinal),
        )

    def finalize(self) -> None:
        cursor = self.connection.execute(
            "SELECT text_key FROM texts WHERE occurrences>1 ORDER BY first_ordinal"
        )
        for number, (text,) in enumerate(cursor, start=1):
            self.connection.execute(
                "UPDATE texts SET group_id=? WHERE text_key=?",
                (f"exact-{number:06d}", text),
            )
        self.connection.commit()
        self.connection.execute("BEGIN")

    def context(
        self, record: SourceRecord, ordinal: int
    ) -> tuple[bool, bool | None, str | None, int]:
        row = self.connection.execute(
            "SELECT c.ordinal, t.group_id, COALESCE(t.occurrences, 1) "
            "FROM comments c LEFT JOIN texts t "
            "ON c.text_key=t.text_key WHERE c.id=?",
            (record.record_id,),
        ).fetchone()
        if row is None:
            raise SourceReadError("source_changed") from None
        first, group, occurrences = row
        present = None
        if record.parent_id is not None:
            present = (
                self.connection.execute(
                    "SELECT 1 FROM comments WHERE id=? AND group_id=? AND parent_id IS NULL",
                    (record.parent_id, record.group_id),
                ).fetchone()
                is not None
            )
        return first == ordinal, present, group, occurrences

    def begin_record(self) -> None:
        self.connection.execute("SAVEPOINT output_record")

    def emit(self, record_id: str) -> None:
        self.connection.execute(
            "UPDATE texts SET emitted=emitted+1 WHERE group_id IS NOT NULL "
            "AND text_key=(SELECT text_key FROM comments WHERE id=?)",
            (record_id,),
        )

    def finish_record(self, *, rollback: bool = False) -> None:
        if rollback:
            self.connection.execute("ROLLBACK TO output_record")
        self.connection.execute("RELEASE output_record")

    def group_counts(self) -> tuple[int, int]:
        return self.connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(emitted), 0) FROM texts WHERE group_id IS NOT NULL AND emitted>0"
        ).fetchone()

    def cached_analysis(self, text: str, language: str) -> str | None:
        row = self.connection.execute(
            "SELECT result FROM analyses WHERE text=? AND language=?", (text, language)
        ).fetchone()
        return None if row is None else row[0]

    def store_analysis(self, text: str, language: str, result: str) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO analyses(text, language, result) VALUES (?, ?, ?)",
            (text, language, result),
        )

    def add_name(self, language: str, key: str, text: str, group_id: str) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO name_hits(language, key, text, group_id) VALUES (?, ?, ?, ?)",
            (language, key, text, group_id),
        )

    def frequent_names(
        self, min_comments: int, min_videos: int
    ) -> dict[str, frozenset[str]]:
        found: dict[str, set[str]] = {}
        for language, key in self.connection.execute(
            "SELECT language, key FROM name_hits GROUP BY language, key "
            "HAVING COUNT(DISTINCT text)>=? AND COUNT(DISTINCT group_id)>=?",
            (min_comments, min_videos),
        ):
            found.setdefault(language, set()).add(key)
        return {language: frozenset(keys) for language, keys in found.items()}

    def close(self) -> None:
        self.connection.close()
