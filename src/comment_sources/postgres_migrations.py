import os
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import psycopg
from psycopg import sql

from comment_sources.errors import StorageError
from comment_sources.postgres_storage import connect_comment_db


def migrate_comment_db(
    dsn: str, directory: Path, *, app_role: str | None = None
) -> None:
    scripts = sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    if not scripts:
        raise StorageError("Не найдены миграции комментариев")
    try:
        migrations = {}
        for path in scripts:
            payload = path.read_bytes()
            migrations[path.name] = (
                sha256(payload).hexdigest(),
                payload.decode("utf-8"),
            )
    except (OSError, UnicodeError):
        raise StorageError("Не удалось прочитать миграции комментариев") from None

    try:
        with closing(connect_comment_db(dsn)) as connection, connection.transaction():
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(current_schema()), hashtext(%s))",
                ("analysis_trends_comment_migrations",),
            )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS comment_schema_migrations (
                    name TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL
                )
                """)
            applied = dict(
                connection.execute("SELECT name, sha256 FROM comment_schema_migrations")
            )
            if any(
                name not in migrations or migrations[name][0] != digest
                for name, digest in applied.items()
            ):
                raise StorageError(
                    "Применённые миграции комментариев отличаются от релиза"
                )

            for name, (digest, statement) in migrations.items():
                if name not in applied:
                    connection.execute(statement)
                    connection.execute(
                        "INSERT INTO comment_schema_migrations (name, sha256) VALUES (%s, %s)",
                        (name, digest),
                    )

            if app_role is not None:
                connection.execute(
                    sql.SQL(
                        "GRANT SELECT, INSERT ON TABLE comment_records TO {}"
                    ).format(sql.Identifier(app_role))
                )
    except (psycopg.Error, UnicodeError) as error:
        kind = type(error).__name__
    else:
        return
    raise StorageError(f"Не удалось применить миграции комментариев ({kind})")


if __name__ == "__main__":
    parser = ArgumentParser(description="Применить миграции хранилища комментариев")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--app-role")
    args = parser.parse_args()
    try:
        migrate_comment_db(
            os.environ.get("COMMENTS_MIGRATION_DSN", ""),
            args.directory,
            app_role=args.app_role,
        )
    except StorageError as error:
        raise SystemExit(str(error)) from None
