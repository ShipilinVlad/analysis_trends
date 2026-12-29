from collections.abc import Sequence
from contextlib import closing

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from comment_sources.contracts import SourceRecord
from comment_sources.errors import StorageError

_INSERT_COMMENT = """
    INSERT INTO comment_records (
        source, record_id, group_id, parent_id, text,
        published_at, updated_at, collected_at, label
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (source, record_id) DO NOTHING
"""


class PostgresStorageError(StorageError):
    def __init__(self, kind: str, sqlstate: str | None) -> None:
        self.kind = kind
        self.sqlstate = sqlstate
        details = f"{kind} / {sqlstate}" if sqlstate else kind
        super().__init__(f"Не удалось сохранить страницу комментариев ({details})")


def connect_comment_db(dsn: str) -> psycopg.Connection:
    if "\x00" in dsn:
        raise StorageError("Недопустимый нулевой байт в строке подключения")
    target = conninfo_to_dict(dsn)
    if not (target.get("dbname") or target.get("service")):
        raise StorageError("В строке подключения укажите базу или сервис PostgreSQL")
    return psycopg.connect(dsn, connect_timeout=5)


def check_comment_db(dsn: str) -> None:
    try:
        with closing(connect_comment_db(dsn)) as connection:
            allowed = connection.execute(
                """
                SELECT has_table_privilege('comment_records', 'SELECT')
                   AND has_table_privilege('comment_records', 'INSERT')
                """
            ).fetchone()
    except (psycopg.Error, UnicodeError):
        pass
    else:
        if allowed == (True,):
            return
    raise StorageError("Хранилище VK недоступно для чтения и записи")


def save_comment_page(dsn: str, source: str, records: Sequence[SourceRecord]) -> int:
    """Зафиксировать страницу в PostgreSQL и вернуть число новых строк.

    Для каждого ключа сохраняется первая зафиксированная версия. Пустая
    страница возвращает 0 без соединения. Схема создаётся миграцией заранее.
    Нулевой байт в тексте или метке вызывает StorageError для всей страницы.
    """
    if not records:
        return 0
    if any(
        "\x00" in record.text or "\x00" in (record.label or "") for record in records
    ):
        raise StorageError("Недопустимый нулевой байт в тексте или метке комментария")

    # Общий порядок взятия блокировок для страниц с пересекающимися ключами.
    rows = [
        (
            source,
            record.record_id,
            record.group_id,
            record.parent_id,
            record.text,
            record.published_at,
            record.updated_at,
            record.collected_at,
            record.label,
        )
        for record in sorted(records, key=lambda record: record.record_id)
    ]
    try:
        with (
            closing(connect_comment_db(dsn)) as connection,
            connection.transaction(),
            connection.cursor() as cursor,
        ):
            cursor.executemany(_INSERT_COMMENT, rows)
            inserted = cursor.rowcount
        return inserted
    except psycopg.Error as error:
        failure = PostgresStorageError(type(error).__name__, error.sqlstate)
    except UnicodeError as error:
        failure = PostgresStorageError(type(error).__name__, None)
    raise failure


def read_comment_page(
    dsn: str, source: str, group_id: str, *, offset: int, limit: int
) -> tuple[SourceRecord, ...]:
    try:
        with (
            closing(connect_comment_db(dsn)) as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            rows = cursor.execute(
                """
                SELECT record_id, group_id, parent_id, text,
                       published_at, updated_at, collected_at, label
                FROM comment_records
                WHERE source = %s AND group_id = %s
                ORDER BY published_at, record_id
                LIMIT %s OFFSET %s
                """,
                (source, group_id, limit, offset),
            ).fetchall()
    except (psycopg.Error, UnicodeError):
        pass
    else:
        return tuple(SourceRecord.model_validate(row) for row in rows)
    raise StorageError("Не удалось прочитать комментарии из PostgreSQL")
