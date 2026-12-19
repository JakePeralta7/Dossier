"""Alembic environment for Dossier.

Migrations are intentionally synchronous (``create_engine``, not
``create_async_engine``) and use the DDL-capable migration URL. The application
itself always uses the async psycopg driver.

The API never runs migrations. Compose's one-shot ``migrate`` service does, and
only that service receives ``DOSSIER_MIGRATION_DATABASE_URL``.
"""

from __future__ import annotations

import re
from logging.config import fileConfig
from typing import Any

from alembic import context

# Import every model module so all mappers are registered before metadata is read.
import app.models  # noqa: F401
from app.config import settings
from app.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _sync_url() -> str:
    """Return a synchronous psycopg URL for the migration connection.

    ``config.attributes["url"]`` lets tests target a disposable database without
    mutating process-wide settings.
    """
    override = config.attributes.get("url")
    url = str(override or settings.migration_database_url or settings.database_url)
    if url.startswith("postgresql+asyncpg://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql+asyncpg://")
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _normalize_default(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    # Postgres and SQLAlchemy spell the same clock differently.
    text = re.sub(
        r"^(?:now\(\)|CURRENT_TIMESTAMP(?:\(\d+\))?|transaction_timestamp\(\))$",
        "now()",
        text,
        flags=re.IGNORECASE,
    )
    # Drop harmless casts around literals: 'x'::text, ('{}'::jsonb), etc.
    text_ = re.sub(
        r"::(?:text|character varying|citext|jsonb|json|uuid|real|"
        r"double precision|integer|bigint|boolean)(?:\[\])?",
        "",
        text,
    )
    text_ = re.sub(r"^\((.*)\)$", r"\1", text_)
    text_ = re.sub(r"^'(.*)'$", r"\1", text_)
    return text_


def compare_server_default(
    _context: Any,
    _inspected_column: Any,
    _metadata_column: Any,
    rendered_inspected_default: str | None,
    _inspected_default: Any,
    rendered_metadata_default: str | None,
) -> bool | None:
    """Tell Alembic when two server defaults are semantically equal.

    Alembic 1.20 passes the metadata default object before its rendered text;
    only the rendered strings are compared here.
    """
    if rendered_inspected_default is None or rendered_metadata_default is None:
        return None
    normalized_inspected = _normalize_default(rendered_inspected_default)
    normalized_metadata = _normalize_default(rendered_metadata_default)
    return normalized_inspected != normalized_metadata


def render_item(type_: str, obj: Any, autogen_context: Any) -> str | bool:
    """Render pgvector types with the imports autogenerate needs."""
    from pgvector.sqlalchemy import HALFVEC, VECTOR

    if type_ == "type" and isinstance(obj, VECTOR):
        autogen_context.imports.add("from pgvector.sqlalchemy import VECTOR")
        return f"VECTOR({obj.dim})"
    if type_ == "type" and isinstance(obj, HALFVEC):
        autogen_context.imports.add("from pgvector.sqlalchemy import HALFVEC")
        return f"HALFVEC({obj.dim})"
    return False


def _configure(**kwargs: Any) -> None:
    context.configure(
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=compare_server_default,
        render_item=render_item,
        **kwargs,
    )


def run_migrations_offline() -> None:
    url = _sync_url()
    _configure(
        url=url,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    from sqlalchemy.pool import NullPool

    from app.db.engine import create_sync_engine
    from app.db.migration_lock import migration_lock

    url = _sync_url().replace("%", "%%")
    config.set_main_option("sqlalchemy.url", url)
    connectable = create_sync_engine(
        config.get_main_option("sqlalchemy.url"), settings, poolclass=NullPool
    )
    try:
        # DT9 (T58 pattern): serialise the whole run -- every entry point
        # (the Compose migrate service, a manual operator upgrade, the test
        # suite) funnels through here. The lock connection is dedicated and
        # pinned; offline mode needs none because it never opens a session.
        with migration_lock(_sync_url()), connectable.connect() as connection:
            _configure(connection=connection)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
