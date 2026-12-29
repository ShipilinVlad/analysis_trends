import os
from pathlib import Path
from uuid import uuid4

import pytest


@pytest.fixture
def postgres_schema_dsn():
    base_dsn = os.environ.get("COMMENTS_TEST_POSTGRES_DSN")
    if not base_dsn:
        pytest.skip("Укажите COMMENTS_TEST_POSTGRES_DSN для проверки PostgreSQL")

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = f"test_comments_{uuid4().hex}"
    schema_name = sql.Identifier(schema)
    with psycopg.connect(base_dsn, connect_timeout=5) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema_name))

    try:
        yield make_conninfo(
            base_dsn, options=f"-c search_path={schema} -c statement_timeout=10000"
        )
    finally:
        with psycopg.connect(base_dsn, connect_timeout=5) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema_name))


@pytest.fixture
def postgres_dsn(postgres_schema_dsn):
    from comment_sources.postgres_migrations import migrate_comment_db

    migrate_comment_db(
        postgres_schema_dsn, Path(__file__).resolve().parents[1] / "db/migrations"
    )
    return postgres_schema_dsn
