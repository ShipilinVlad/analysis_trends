from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier

import pytest

from comment_sources.contracts import SourceRecord
from comment_sources.vk_comments import parse_vk_comment_page


def test_migration_repeats_and_rejects_modified_history(postgres_schema_dsn, tmp_path):
    from shutil import copytree

    import psycopg

    from comment_sources.errors import StorageError
    from comment_sources.postgres_migrations import migrate_comment_db

    scripts = Path(__file__).resolve().parents[1] / "db/migrations"
    start = Barrier(2)

    def apply():
        start.wait(timeout=5)
        migrate_comment_db(postgres_schema_dsn, scripts)

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(apply) for _ in range(2)]
        for run in runs:
            run.result(timeout=15)

    altered = copytree(scripts, tmp_path / "migrations")
    with (altered / "0001_comment_records.sql").open("a", encoding="utf-8") as file:
        file.write("\n-- changed after release\n")
    with pytest.raises(StorageError, match="отличаются от релиза"):
        migrate_comment_db(postgres_schema_dsn, altered)

    with psycopg.connect(postgres_schema_dsn, connect_timeout=5) as connection:
        assert connection.execute(
            "SELECT count(*) FROM comment_schema_migrations"
        ).fetchone() == (2,)


def _vk_page() -> tuple[SourceRecord, ...]:
    page = parse_vk_comment_page(
        {
            "response": {
                "items": [
                    {"id": 1, "date": 0, "text": "Кавычки ' и 100%"},
                    {"id": 2, "date": 1, "text": "Второй комментарий"},
                    {"id": 3, "date": 2, "text": "Третий комментарий"},
                ]
            }
        },
        owner_id=-123,
        post_id=456,
        next_page_token=None,
    )
    return tuple(item.value for item in page.items)


def _stored_records(dsn: str, source: str) -> list[SourceRecord]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT record_id, group_id, parent_id, text,
                   published_at, updated_at, collected_at, label
            FROM comment_records
            WHERE source = %s
            ORDER BY record_id
            """,
            (source,),
        ).fetchall()
    return [SourceRecord.model_validate(row) for row in rows]


def test_replay_preserves_first_version_and_keeps_sources_separate(postgres_dsn):
    from comment_sources.postgres_storage import save_comment_page

    first, second, third = _vk_page()
    at = datetime(2026, 12, 9, 15, 30, tzinfo=UTC)
    reply = second.model_copy(
        update={
            "parent_id": first.record_id,
            "updated_at": at,
            "collected_at": at,
            "label": "neutral",
        }
    )
    page = (first, reply, third)

    assert save_comment_page(postgres_dsn, "vk", page) == 3
    assert save_comment_page(postgres_dsn, "vk", page) == 0
    revision = first.model_copy(update={"text": "Изменённый текст"})
    fresh = third.model_copy(update={"record_id": "vk_-123_456_4"})
    assert save_comment_page(postgres_dsn, "vk", (revision, fresh)) == 1
    assert save_comment_page(postgres_dsn, "import", (revision,)) == 1

    assert _stored_records(postgres_dsn, "vk") == [*page, fresh]
    assert _stored_records(postgres_dsn, "import") == [revision]


def test_concurrent_same_page_in_opposite_orders(postgres_dsn):
    import psycopg

    from comment_sources.postgres_storage import save_comment_page

    with psycopg.connect(postgres_dsn, connect_timeout=5) as connection:
        connection.execute("""
            CREATE FUNCTION delay_comment_insert() RETURNS TRIGGER LANGUAGE plpgsql AS $$
            BEGIN
                PERFORM pg_sleep(0.20);
                RETURN NEW;
            END;
            $$
            """)
        connection.execute("""
            CREATE TRIGGER delay_comment_insert AFTER INSERT ON comment_records
            FOR EACH ROW EXECUTE FUNCTION delay_comment_insert()
            """)

    page = _vk_page()
    start = Barrier(2)

    def write(records: tuple[SourceRecord, ...]) -> int:
        start.wait(timeout=5)
        return save_comment_page(postgres_dsn, "vk", records)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(write, page)
        right = pool.submit(write, page[::-1])
        assert sorted((left.result(timeout=15), right.result(timeout=15))) == [0, 3]

    assert _stored_records(postgres_dsn, "vk") == list(page)


@pytest.mark.parametrize(
    ("constraint", "sqlstate"),
    [
        ("CHECK (text <> 'Второй комментарий')", "23514"),
        ("UNIQUE (group_id) DEFERRABLE INITIALLY DEFERRED", "23505"),
    ],
    ids=["insert-failure", "commit-failure"],
)
def test_failed_page_rolls_back_and_can_be_retried(
    postgres_dsn, constraint, sqlstate, monkeypatch
):
    import psycopg

    from comment_sources.postgres_storage import PostgresStorageError, save_comment_page

    with psycopg.connect(postgres_dsn, connect_timeout=5) as connection:
        connection.execute(
            f"ALTER TABLE comment_records ADD CONSTRAINT reject_page {constraint}"
        )

    page = _vk_page()
    connect = psycopg.connect
    writer_connections = []
    with ExitStack() as cleanup, monkeypatch.context() as patch:

        def track_connect(*args, **kwargs):
            connection = connect(*args, **kwargs)
            cleanup.callback(connection.close)
            writer_connections.append(connection)
            return connection

        patch.setattr(psycopg, "connect", track_connect)
        with pytest.raises(PostgresStorageError) as caught:
            save_comment_page(postgres_dsn, "vk", page)
        assert len(writer_connections) == 1
        assert writer_connections[0].closed

    assert caught.value.sqlstate == sqlstate
    assert caught.value.__context__ is None
    assert _stored_records(postgres_dsn, "vk") == []

    with psycopg.connect(postgres_dsn, connect_timeout=5) as connection:
        connection.execute("ALTER TABLE comment_records DROP CONSTRAINT reject_page")

    assert save_comment_page(postgres_dsn, "vk", page) == 3
    assert _stored_records(postgres_dsn, "vk") == list(page)


@pytest.mark.parametrize("field", ["text", "label"])
def test_nul_in_source_record_rejects_the_whole_page(postgres_dsn, field):
    from comment_sources.errors import StorageError
    from comment_sources.postgres_storage import save_comment_page

    first, second, _ = _vk_page()
    malformed = SourceRecord.model_validate(second.model_dump() | {field: "A\x00B"})

    with pytest.raises(StorageError, match="нулевой байт в тексте или метке"):
        save_comment_page(postgres_dsn, "vk", (first, malformed))

    assert _stored_records(postgres_dsn, "vk") == []


def test_empty_page_does_not_open_connection():
    pytest.importorskip("psycopg")

    from comment_sources.postgres_storage import save_comment_page

    assert save_comment_page("not a PostgreSQL DSN", "vk", ()) == 0


@pytest.mark.parametrize(
    "dsn",
    [" ", "postgresql://", "dbname=", "host=localhost", "\x00", "dbname=ignored\x00"],
)
def test_invalid_dsn_does_not_connect(dsn, monkeypatch):
    psycopg = pytest.importorskip("psycopg")

    from comment_sources.errors import StorageError
    from comment_sources.postgres_storage import save_comment_page

    def unexpected_connect(*args, **kwargs):
        pytest.fail("Вызов драйвера с некорректной строкой подключения")

    monkeypatch.setattr(psycopg, "connect", unexpected_connect)
    with pytest.raises(StorageError, match="строк[ае] подключения"):
        save_comment_page(dsn, "vk", _vk_page())


def test_connection_error_does_not_include_connection_string():
    pytest.importorskip("psycopg")

    from comment_sources.postgres_storage import PostgresStorageError, save_comment_page

    fake_secret = "password-that-must-not-be-logged"
    with pytest.raises(PostgresStorageError) as caught:
        save_comment_page(f"{fake_secret}=unknown", "vk", _vk_page())

    assert caught.value.kind == "ProgrammingError"
    assert caught.value.sqlstate is None
    assert caught.value.__context__ is None
    assert fake_secret not in str(caught.value)
