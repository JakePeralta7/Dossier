"""Automated real backup -> restore round-trip drill for Dossier.

The drill follows the operator procedure in ``docs/infra.md`` (``## Backup and
restore``) against disposable real services:

1. Run Alembic ``upgrade head`` and seed a migrated PostgreSQL database with
   FK-linked rows (show/season/episode/source/person), an encrypted settings
   secret, auth rows and a real font resource blob plus a dataset object in a
   real S3-compatible bucket.
2. Back up PostgreSQL with ``pg_dump -Fc``, the config directory by copy and
   the bucket by listing/downloading every object (provider-neutral S3 API).
3. Simulate loss: drop the source database, delete the bucket and remove the
   source config directory.
4. Restore into fresh state: ``pg_restore --clean --if-exists`` into a new
   database, recreate the bucket from the object backup and copy the config
   directory back.
5. Verify the restored state: Alembic revision, per-table row counts and row
   checksums, constraints, extensions, encrypted-secret decryption (and
   fail-closed wrong-key behavior), config file digests and bucket manifest
   digests.
6. Boot the real API against the restored database, restored config directory
   and restored bucket (same ``DOSSIER_SETTINGS_KEY`` bootstrap material) and
   verify ``/health``, ``/readyz`` and that API reads return the restored rows
   and the exact restored resource blob bytes.
7. Clean up the scratch databases and bucket and verify they are gone.

Fail-closed configuration:

- ``DOSSIER_TEST_DATABASE_URL`` (or ``--database-url``) must target a
  disposable database whose name contains ``_test``; only uniquely named
  scratch databases are created/dropped on that server.
- ``DOSSIER_DRILL_S3_ENDPOINT_URL`` must be a loopback ``http(s)`` endpoint;
  ``DOSSIER_DRILL_S3_ACCESS_KEY`` / ``DOSSIER_DRILL_S3_SECRET_KEY`` are read
  from the environment only (never argv) and the bucket is uniquely named and
  deleted at the end.
- ``pg_dump``/``pg_restore`` come from ``PATH``/``--pg-bin-dir`` or from
  ``--pg-docker-image``/``DOSSIER_DRILL_PG_DOCKER_IMAGE`` via ``docker run --rm
  --network host``. The explicit docker image takes precedence over host
  binaries so CI deterministically uses the pinned client; the chosen client's
  major version is checked against the server's before dumping. Missing
  prerequisites are a config error (exit 2); there is no silent skip.

Unsupported storage paths (documented in ``docs/infra.md``): raw ``pgdata``
volume snapshots, ``workcache`` scratch, Valkey queue state, provider-native
bucket snapshots/versioning/object-lock, and deployment bootstrap secrets that
are not derived from ``DOSSIER_SETTINGS_KEY`` (for example
``DOSSIER_EDITOR_TOKEN_SECRET`` or the PostgreSQL password) are outside this
drill's scope.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from quoin_devtools.pytest_helpers import require_destructive_database_url

ROOT = Path(__file__).resolve().parents[2]
DATABASE_URL_ENV = "DOSSIER_TEST_DATABASE_URL"
DESTRUCTIVE_OVERRIDE_ENV = "DOSSIER_TEST_ALLOW_DESTRUCTIVE"
DEFAULT_DATABASE_URL = "postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test"
DEFAULT_VALKEY_URL = "redis://127.0.0.1:6379/0"

S3_ENDPOINT_ENV = "DOSSIER_DRILL_S3_ENDPOINT_URL"
S3_ACCESS_ENV = "DOSSIER_DRILL_S3_ACCESS_KEY"
S3_SECRET_ENV = "DOSSIER_DRILL_S3_SECRET_KEY"
PG_DOCKER_IMAGE_ENV = "DOSSIER_DRILL_PG_DOCKER_IMAGE"
PG_BIN_DIR_ENV = "DOSSIER_DRILL_PG_BIN_DIR"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_EXIT_CONFIG = 2
_EXIT_FAILURE = 1
_COMMAND_TIMEOUT_S = 300
_API_TIMEOUT_S = 120.0
_S3_TIMEOUT_S = 60.0


class DrillConfigError(ValueError):
    """Missing/invalid prerequisites or unsafe configuration."""


class DrillFailure(RuntimeError):
    """A drill stage failed after configuration was accepted."""


# --------------------------------------------------------------- configuration


def require_drill_database_url(
    database_url: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Fail closed unless the URL targets a disposable ``*_test*`` database."""

    env = os.environ if environ is None else environ
    try:
        return require_destructive_database_url(
            DATABASE_URL_ENV,
            override_env=DESTRUCTIVE_OVERRIDE_ENV,
            match="contains",
            environ={
                DATABASE_URL_ENV: database_url,
                DESTRUCTIVE_OVERRIDE_ENV: env.get(DESTRUCTIVE_OVERRIDE_ENV, ""),
            },
            missing_message=(
                "Cannot run the backup/restore drill: DOSSIER_TEST_DATABASE_URL is not set. "
                "Point it at a disposable PostgreSQL database whose name contains _test."
            ),
            error_context=(
                "the drill creates/drops uniquely named scratch databases on that server"
            ),
        )
    except pytest.UsageError as exc:
        raise DrillConfigError(str(exc)) from None


@dataclass(frozen=True)
class DbTarget:
    host: str
    port: int
    user: str
    password: str | None
    database: str
    params: tuple[tuple[str, str], ...] = ()

    def public_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "database": self.database,
        }

    def query(self) -> dict[str, str]:
        return dict(self.params)

    def with_database(self, name: str) -> DbTarget:
        return DbTarget(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=name,
            params=self.params,
        )


def parse_database_url(raw: str) -> DbTarget:
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ArgumentError

    try:
        url = make_url(raw)
    except ArgumentError:
        raise DrillConfigError("database URL is not a valid SQLAlchemy URL") from None
    if url.drivername not in {"postgresql+psycopg", "postgresql"}:
        raise DrillConfigError(
            "database URL must use the PostgreSQL psycopg driver (postgresql+psycopg://)"
        )
    if not url.database:
        raise DrillConfigError("database URL must name a database")
    return DbTarget(
        host=url.host or "localhost",
        port=int(url.port or 5432),
        user=url.username or "dossier",
        password=url.password,
        database=url.database,
        params=tuple(sorted((str(key), str(value)) for key, value in url.query.items())),
    )


def database_url_with_name(raw_url: str, database: str) -> str:
    from sqlalchemy.engine import make_url

    return make_url(raw_url).set(database=database).render_as_string(hide_password=False)


def require_valkey_url(raw: str | None) -> str:
    value = (raw or "").strip()
    if not value:
        raise DrillConfigError("DOSSIER_VALKEY_URL is not set")
    parsed = urlparse(value)
    if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
        raise DrillConfigError("DOSSIER_VALKEY_URL must be a redis:// URL")
    return value


@dataclass(frozen=True)
class S3DrillConfig:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    region: str = "us-east-1"
    addressing_style: str = "path"

    def secrets(self) -> tuple[str, ...]:
        return (self.access_key, self.secret_key)

    def public_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "bucket": self.bucket,
            "region": self.region,
            "addressing_style": self.addressing_style,
            "access_key_present": True,
            "secret_key_present": True,
        }


def require_drill_s3_config(*, environ: Mapping[str, str] | None = None) -> S3DrillConfig:
    env = os.environ if environ is None else environ
    endpoint = env.get(S3_ENDPOINT_ENV, "").strip().rstrip("/")
    access_key = env.get(S3_ACCESS_ENV, "").strip()
    secret_key = env.get(S3_SECRET_ENV, "").strip()
    missing = [
        name
        for name, value in (
            (S3_ENDPOINT_ENV, endpoint),
            (S3_ACCESS_ENV, access_key),
            (S3_SECRET_ENV, secret_key),
        )
        if not value
    ]
    if missing:
        raise DrillConfigError(
            "object storage drill configuration is incomplete; missing environment variables: "
            + ", ".join(missing)
        )
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise DrillConfigError(f"{S3_ENDPOINT_ENV} must be an http(s) URL")
    if parsed.hostname not in LOOPBACK_HOSTS:
        raise DrillConfigError(
            f"{S3_ENDPOINT_ENV} must target a loopback endpoint because the drill deletes and "
            "recreates the scratch bucket"
        )
    return S3DrillConfig(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=f"dossier-drill-{uuid.uuid4().hex[:12]}",
    )


@dataclass(frozen=True)
class PgRunner:
    mode: str
    pg_dump: str
    pg_restore: str
    docker_image: str | None = None


def resolve_pg_runner(
    *,
    pg_docker_image: str | None = None,
    pg_bin_dir: str | None = None,
) -> PgRunner:
    def find(name: str) -> str | None:
        if pg_bin_dir:
            candidate = Path(pg_bin_dir) / (name + (".exe" if os.name == "nt" else ""))
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
            return None
        return shutil.which(name)

    if pg_docker_image and pg_docker_image.strip():
        # An explicit container image is an operator choice for a pinned client
        # (CI passes the matching pg19 image even though the hosted runner has
        # an older host pg_dump on PATH). It always wins over host binaries.
        if shutil.which("docker") is None:
            raise DrillConfigError(
                "docker is not on PATH for the configured --pg-docker-image / "
                f"{PG_DOCKER_IMAGE_ENV}"
            )
        return PgRunner(
            mode="docker",
            pg_dump="pg_dump",
            pg_restore="pg_restore",
            docker_image=pg_docker_image.strip(),
        )
    dump_bin = find("pg_dump")
    restore_bin = find("pg_restore")
    if dump_bin and restore_bin:
        return PgRunner(mode="direct", pg_dump=dump_bin, pg_restore=restore_bin)
    raise DrillConfigError(
        "pg_dump and pg_restore were not found on PATH"
        + (f" or in {pg_bin_dir}" if pg_bin_dir else "")
        + "; install PostgreSQL client tools or set --pg-docker-image / "
        + f"{PG_DOCKER_IMAGE_ENV} (requires docker)"
    )


# ------------------------------------------------------------- database engine


def parse_pg_client_major(version_output: str) -> int:
    match = re.search(r"pg_(?:dump|restore)\s+\(PostgreSQL\)\s+(\d+)", version_output)
    if match is None:
        raise DrillFailure("could not parse the PostgreSQL client version from pg_dump --version")
    return int(match.group(1))


def pg_client_major(runner: PgRunner) -> int:
    if runner.mode == "direct":
        command = [runner.pg_dump, "--version"]
        env = _minimal_env(("PATH", "HOME", "LANG", "LD_LIBRARY_PATH"))
    elif runner.mode == "docker":
        assert runner.docker_image is not None
        command = [
            "docker",  # noqa: S607 - docker resolved via PATH on purpose
            "run",
            "--rm",
            runner.docker_image,
            "pg_dump",
            "--version",
        ]
        env = _minimal_env(
            ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR")
        )
    else:  # pragma: no cover - guarded by resolve_pg_runner
        raise DrillConfigError(f"unsupported pg runner mode {runner.mode!r}")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=_COMMAND_TIMEOUT_S,
            check=False,
        )
    except OSError as exc:
        raise DrillFailure(f"could not check pg_dump version: {type(exc).__name__}") from None
    except subprocess.TimeoutExpired:
        raise DrillFailure("timed out checking pg_dump version") from None
    if result.returncode != 0:
        raise DrillFailure(f"could not check pg_dump version (exit code {result.returncode})")
    return parse_pg_client_major(result.stdout + result.stderr)


def server_major(target: DbTarget) -> int:
    with _connect(target) as connection:
        row = connection.execute("SELECT current_setting('server_version_num')").fetchone()
    if row is None or not str(row[0]).isdigit():
        raise DrillFailure("could not read the PostgreSQL server major version")
    return int(str(row[0])) // 10000


def require_matching_pg_major(client_major: int, server_major_value: int) -> None:
    if client_major == server_major_value:
        return
    raise DrillFailure(
        f"PostgreSQL client major {client_major} does not match server major "
        f"{server_major_value}; pass --pg-docker-image / {PG_DOCKER_IMAGE_ENV} with a "
        "matching PostgreSQL client image"
    )


def _pg_query_env(target: DbTarget) -> dict[str, str]:
    env: dict[str, str] = {}
    if target.password is not None:
        env["PGPASSWORD"] = target.password
    for key, value in target.params:
        safe_key = re.sub(r"[^A-Za-z0-9_]", "_", key).upper()
        env[f"PG{safe_key}"] = value
    return env


def _minimal_env(keys: Iterable[str], *, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {key: os.environ[key] for key in keys if key in os.environ}
    if extra:
        env.update(extra)
    return env


def build_pg_dump_args(target: DbTarget, output_path: str) -> list[str]:
    return [
        "pg_dump",
        "--format=custom",
        "--no-password",
        f"--file={output_path}",
        f"--host={target.host}",
        f"--port={target.port}",
        f"--username={target.user}",
        f"--dbname={target.database}",
    ]


def build_pg_restore_args(target: DbTarget, input_path: str) -> list[str]:
    return [
        "pg_restore",
        "--clean",
        "--if-exists",
        "--no-password",
        f"--host={target.host}",
        f"--port={target.port}",
        f"--username={target.user}",
        f"--dbname={target.database}",
        input_path,
    ]


def _run_pg_command(
    runner: PgRunner,
    *,
    tool: str,
    target: DbTarget,
    dump_path: Path,
    build_args: Callable[[str], list[str]],
) -> subprocess.CompletedProcess[str]:
    pg_env = _pg_query_env(target)
    if runner.mode == "direct":
        executable = runner.pg_dump if tool == "pg_dump" else runner.pg_restore
        command = [executable, *build_args(str(dump_path))[1:]]
        env = _minimal_env(
            ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH"),
            extra=pg_env,
        )
    elif runner.mode == "docker":
        assert runner.docker_image is not None
        mount_dir = dump_path.parent
        container_path = f"/work/{dump_path.name}"
        docker_prefix = [
            "docker",  # noqa: S607 - docker resolved via PATH on purpose
            "run",
            "--rm",
            "--network",
            "host",
            "-v",
            f"{mount_dir}:/work:rw",
            "-w",
            "/work",
        ]
        for key in pg_env:
            docker_prefix += ["-e", key]
        command = [
            *docker_prefix,
            runner.docker_image,
            tool,
            *build_args(container_path)[1:],
        ]
        env = _minimal_env(
            ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR"),
            extra=pg_env,
        )
    else:  # pragma: no cover - guarded by resolve_pg_runner
        raise DrillConfigError(f"unsupported pg runner mode {runner.mode!r}")

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=_COMMAND_TIMEOUT_S,
            check=False,
        )
    except OSError as exc:
        raise DrillFailure(f"{tool} could not start: {type(exc).__name__}") from None
    except subprocess.TimeoutExpired:
        raise DrillFailure(f"{tool} timed out after {_COMMAND_TIMEOUT_S}s") from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        tail = " | ".join(detail[-4:])
        raise DrillFailure(f"{tool} failed with exit code {result.returncode}: {tail}")
    return result


def pg_dump_database(runner: PgRunner, target: DbTarget, dump_path: Path) -> None:
    _run_pg_command(
        runner,
        tool="pg_dump",
        target=target,
        dump_path=dump_path,
        build_args=lambda path: build_pg_dump_args(target, path),
    )


def pg_restore_database(runner: PgRunner, target: DbTarget, dump_path: Path) -> None:
    _run_pg_command(
        runner,
        tool="pg_restore",
        target=target,
        dump_path=dump_path,
        build_args=lambda path: build_pg_restore_args(target, path),
    )


def pg_list_dump_archive(runner: PgRunner, target: DbTarget, dump_path: Path) -> str:
    result = _run_pg_command(
        runner,
        tool="pg_restore",
        target=target,
        dump_path=dump_path,
        build_args=lambda path: ["pg_restore", "--list", "--no-password", path],
    )
    return result.stdout


def _connect(target: DbTarget, *, autocommit: bool = False) -> Any:
    import psycopg

    kwargs: dict[str, Any] = {
        "host": target.host,
        "port": target.port,
        "user": target.user,
        "dbname": target.database,
        "connect_timeout": 10,
        "autocommit": autocommit,
    }
    if target.password is not None:
        kwargs["password"] = target.password
    kwargs.update(target.query())
    return psycopg.connect(**kwargs)


def _quote_ident(name: str) -> Any:
    from psycopg import sql

    return sql.Identifier(name)


def _sql(name: str) -> Any:
    from psycopg import sql

    return sql.SQL(name)


def create_scratch_database(admin: DbTarget, name: str) -> None:
    with _connect(admin, autocommit=True) as connection:
        connection.execute(_sql("CREATE DATABASE {}").format(_quote_ident(name)))


def drop_scratch_database(admin: DbTarget, name: str) -> None:
    with _connect(admin, autocommit=True) as connection:
        connection.execute(
            _sql("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(_quote_ident(name))
        )


def database_exists(admin: DbTarget, name: str) -> bool:
    with _connect(admin, autocommit=True) as connection:
        row = connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
    return row is not None


def scratch_database_names(base_name: str) -> tuple[str, str]:
    if "_test" not in base_name:
        raise DrillConfigError("base test database name must contain _test")
    if not re.fullmatch(r"[a-z0-9_]+", base_name):
        raise DrillConfigError(
            "base test database name must contain only lowercase letters, digits and underscores"
        )
    suffix = uuid.uuid4().hex[:8]
    source = f"{base_name}_drill_src_{suffix}"
    restored = f"{base_name}_drill_dst_{suffix}"
    if len(source) > 63 or len(restored) > 63:
        raise DrillConfigError(
            "base test database name is too long to derive <=63-character scratch database names"
        )
    return source, restored


# --------------------------------------------------------------- verification


@dataclass(frozen=True)
class DatabaseSnapshot:
    alembic_version: str | None
    extensions: tuple[str, ...]
    tables: tuple[tuple[str, int], ...]
    checksums: tuple[tuple[str, str], ...]
    constraints: tuple[str, ...]


def capture_database_snapshot(target: DbTarget) -> DatabaseSnapshot:
    with _connect(target) as connection:
        connection.execute("SET TIME ZONE 'UTC'")
        connection.execute("SET datestyle = 'ISO, MDY'")
        connection.execute("SET intervalstyle = 'postgres'")
        connection.execute("SET extra_float_digits = 1")
        row = connection.execute("SELECT version_num FROM alembic_version").fetchone()
        alembic_version = str(row[0]) if row is not None else None
        extensions = tuple(
            str(item[0])
            for item in connection.execute("SELECT extname FROM pg_extension ORDER BY 1").fetchall()
        )
        tables = [
            str(item[0])
            for item in connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY 1"
            ).fetchall()
        ]
        counts: list[tuple[str, int]] = []
        checksums: list[tuple[str, str]] = []
        for table in tables:
            ident = _quote_ident(table).as_string(connection)
            count = connection.execute(f"SELECT count(*) FROM public.{ident}").fetchone()
            checksum = connection.execute(
                f"SELECT coalesce(md5(string_agg(t::text, E'\\n' ORDER BY t::text)), '') "
                f"FROM public.{ident} t"
            ).fetchone()
            counts.append((table, int(count[0]) if count is not None else 0))
            checksums.append((table, str(checksum[0]) if checksum is not None else ""))
        constraints = tuple(
            str(item[0])
            for item in connection.execute(
                "SELECT conname::text || ':' || contype::text || ':' || pg_get_constraintdef(oid) "
                "FROM pg_constraint "
                "WHERE connamespace = (SELECT oid FROM pg_namespace WHERE nspname = 'public') "
                "ORDER BY 1"
            ).fetchall()
        )
    return DatabaseSnapshot(
        alembic_version=alembic_version,
        extensions=extensions,
        tables=tuple(counts),
        checksums=tuple(checksums),
        constraints=constraints,
    )


def compare_database_snapshots(expected: DatabaseSnapshot, actual: DatabaseSnapshot) -> list[str]:
    problems: list[str] = []
    if expected.alembic_version != actual.alembic_version:
        problems.append(
            f"alembic_version is {actual.alembic_version!r}, expected {expected.alembic_version!r}"
        )
    if expected.extensions != actual.extensions:
        problems.append(f"extensions {actual.extensions!r} do not match {expected.extensions!r}")
    expected_counts = dict(expected.tables)
    actual_counts = dict(actual.tables)
    for table in sorted(set(expected_counts) - set(actual_counts)):
        problems.append(f"missing table {table}")
    for table in sorted(set(actual_counts) - set(expected_counts)):
        problems.append(f"unexpected table {table}")
    for table in sorted(set(expected_counts) & set(actual_counts)):
        if expected_counts[table] != actual_counts[table]:
            problems.append(
                f"{table} row count is {actual_counts[table]}, expected {expected_counts[table]}"
            )
    expected_checksums = dict(expected.checksums)
    actual_checksums = dict(actual.checksums)
    for table in sorted(set(expected_checksums) & set(actual_checksums)):
        if expected_checksums[table] != actual_checksums[table]:
            problems.append(f"{table} row checksum differs")
    if expected.constraints != actual.constraints:
        missing = sorted(set(expected.constraints) - set(actual.constraints))
        extra = sorted(set(actual.constraints) - set(expected.constraints))
        problems.append(f"constraints differ (missing={missing[:3]}, extra={extra[:3]})")
    return problems


def snapshot_public_dict(snapshot: DatabaseSnapshot) -> dict[str, Any]:
    counts = dict(snapshot.tables)
    return {
        "alembic_version": snapshot.alembic_version,
        "tables": len(counts),
        "rows": sum(counts.values()),
        "extensions": list(snapshot.extensions),
        "constraints": len(snapshot.constraints),
    }


def tree_digest(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    digest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            digest[relative] = f"symlink:{os.readlink(path)}"
        elif path.is_file():
            digest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def compare_trees(expected: Mapping[str, str], actual: Mapping[str, str]) -> list[str]:
    problems: list[str] = []
    for name in sorted(set(expected) - set(actual)):
        problems.append(f"missing config file {name}")
    for name in sorted(set(actual) - set(expected)):
        problems.append(f"unexpected config file {name}")
    for name in sorted(set(expected) & set(actual)):
        if expected[name] != actual[name]:
            problems.append(f"config file {name} digest differs")
    return problems


@dataclass(frozen=True)
class BucketManifestEntry:
    key: str
    size: int
    sha256: str
    content_type: str = "application/octet-stream"
    blob_file: str = ""


def compare_bucket_manifests(
    expected: Sequence[BucketManifestEntry], actual: Sequence[BucketManifestEntry]
) -> list[str]:
    expected_by_key = {entry.key: entry for entry in expected}
    actual_by_key = {entry.key: entry for entry in actual}
    problems: list[str] = []
    for key in sorted(set(expected_by_key) - set(actual_by_key)):
        problems.append(f"missing object {key}")
    for key in sorted(set(actual_by_key) - set(expected_by_key)):
        problems.append(f"unexpected object {key}")
    for key in sorted(set(expected_by_key) & set(actual_by_key)):
        left = expected_by_key[key]
        right = actual_by_key[key]
        if left.size != right.size:
            problems.append(f"object {key} size is {right.size}, expected {left.size}")
        if left.sha256 != right.sha256:
            problems.append(f"object {key} sha256 differs")
    return problems


# ------------------------------------------------------------------ S3 helpers


def s3_client(config: S3DrillConfig) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=config.endpoint,
        aws_access_key_id=config.access_key,
        aws_secret_access_key=config.secret_key,
        region_name=config.region,
        config=Config(
            s3={"addressing_style": config.addressing_style},
            signature_version="s3v4",
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


def wait_for_s3(client: Any, *, timeout_s: float = _S3_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        try:
            client.list_buckets()
            return
        except Exception as exc:  # noqa: BLE001 - retry until the readiness deadline
            last_error = type(exc).__name__
            time.sleep(0.5)
    raise DrillFailure(f"S3 endpoint did not become reachable within {timeout_s}s ({last_error})")


def _is_not_found(exc: Exception) -> bool:
    response = getattr(exc, "response", {})
    error = response.get("Error", {}) if isinstance(response, dict) else {}
    code = str(error.get("Code", ""))
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode") if response else None
    return code in {"404", "NoSuchBucket", "NoSuchKey", "NotFound"} or status == 404


def _list_all_objects(client: Any, bucket: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    continuation: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = client.list_objects_v2(**kwargs)
        objects.extend(response.get("Contents", []))
        if not response.get("IsTruncated"):
            return objects
        continuation = str(response.get("NextContinuationToken", ""))
        if not continuation:
            raise DrillFailure("S3 listing was truncated without a continuation token")


def create_bucket(client: Any, bucket: str) -> None:
    client.create_bucket(Bucket=bucket)


def delete_bucket_verified(client: Any, bucket: str) -> None:
    try:
        objects = _list_all_objects(client, bucket)
    except Exception as exc:  # noqa: BLE001 - absent bucket is the success state
        if _is_not_found(exc):
            return
        raise DrillFailure(
            f"could not list bucket {bucket} for cleanup: {type(exc).__name__}"
        ) from None
    try:
        for item in objects:
            client.delete_object(Bucket=bucket, Key=str(item["Key"]))
        client.delete_bucket(Bucket=bucket)
    except Exception as exc:  # noqa: BLE001 - absent bucket races are harmless
        if not _is_not_found(exc):
            raise DrillFailure(f"could not delete bucket {bucket}: {type(exc).__name__}") from None
    try:
        client.head_bucket(Bucket=bucket)
    except Exception as exc:  # noqa: BLE001 - expected not-found proves deletion
        if _is_not_found(exc):
            return
        raise DrillFailure(
            f"could not verify deletion of bucket {bucket}: {type(exc).__name__}"
        ) from None
    raise DrillFailure(f"bucket {bucket} still exists after cleanup")


def bucket_is_empty(client: Any, bucket: str) -> bool:
    response = client.list_objects_v2(Bucket=bucket, MaxKeys=1)
    return not response.get("Contents")


def backup_bucket_objects(client: Any, bucket: str, backup_dir: Path) -> list[BucketManifestEntry]:
    backup_dir.mkdir(parents=True, exist_ok=True)
    entries: list[BucketManifestEntry] = []
    for index, item in enumerate(_list_all_objects(client, bucket)):
        key = str(item["Key"])
        head = client.head_object(Bucket=bucket, Key=key)
        content_type = str(head.get("ContentType") or "application/octet-stream")
        response = client.get_object(Bucket=bucket, Key=key)
        data = response["Body"].read()
        response["Body"].close()
        blob_file = f"{index:06d}.blob"
        (backup_dir / blob_file).write_bytes(data)
        entries.append(
            BucketManifestEntry(
                key=key,
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                content_type=content_type,
                blob_file=blob_file,
            )
        )
    (backup_dir / "manifest.json").write_text(
        json.dumps([asdict(entry) for entry in entries], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return entries


def restore_bucket_objects(
    client: Any, bucket: str, backup_dir: Path, entries: Sequence[BucketManifestEntry]
) -> None:
    for entry in entries:
        data = (backup_dir / entry.blob_file).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry.sha256:
            raise DrillFailure(f"local object backup for {entry.key} is corrupt")
        client.put_object(
            Bucket=bucket,
            Key=entry.key,
            Body=data,
            ContentType=entry.content_type,
        )


def read_bucket_manifest(client: Any, bucket: str) -> list[BucketManifestEntry]:
    entries: list[BucketManifestEntry] = []
    for item in _list_all_objects(client, bucket):
        key = str(item["Key"])
        response = client.get_object(Bucket=bucket, Key=key)
        data = response["Body"].read()
        response["Body"].close()
        entries.append(
            BucketManifestEntry(
                key=key,
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    return entries


# ------------------------------------------------------------------- seeding


def run_migrations(database_url: str) -> None:
    from alembic import command
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.attributes["url"] = database_url
    command.upgrade(config, "head")


def _configure_app_environment(
    database_url: str,
    config_dir: Path,
    settings_key: str,
) -> None:
    os.environ["DOSSIER_DATABASE_URL"] = database_url
    os.environ["DOSSIER_MIGRATION_DATABASE_URL"] = database_url
    os.environ["DOSSIER_CONFIG_DIR"] = str(config_dir)
    os.environ["DOSSIER_SETTINGS_KEY"] = settings_key
    os.environ.setdefault("DOSSIER_ENV", "dev")


def _make_font_file(path: Path) -> Path:
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder([".notdef", "A"])
    builder.setupCharacterMap({65: "A"})
    glyphs = {}
    for name in (".notdef", "A"):
        pen = TTGlyphPen(None)
        if name == "A":
            pen.moveTo((0, 0))
            pen.lineTo((0, 700))
            pen.lineTo((500, 700))
            pen.lineTo((500, 0))
            pen.closePath()
        glyphs[name] = pen.glyph()
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics({".notdef": (500, 0), "A": (500, 0)})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": "Dossier Drill", "styleName": "Regular"})
    builder.font["name"].setName("Version 1.0", 5, 3, 1, 0x409)
    builder.setupOS2()
    builder.setupPost()
    path.parent.mkdir(parents=True, exist_ok=True)
    builder.save(path)
    return path


async def _seed_source(
    work_root: Path,
    config_dir: Path,
    s3: S3DrillConfig,
) -> dict[str, Any]:
    import app.config as app_config
    import app.models  # noqa: F401  (populate MODEL_REGISTRY)
    import app.repositories  # noqa: F401  (populate REPOSITORY_REGISTRY)
    from app.core.enums import SourceKind
    from app.core.ids import new_uuid7
    from app.core.oidc import load_or_create_state_key_file
    from app.db.session import engine
    from app.media.storage import UploadItem
    from app.models.auth import AuthToken, AuthUser
    from app.models.source import Source
    from app.services.episodes import EpisodeService
    from app.services.people import PersonService
    from app.services.resources import ResourceService
    from app.services.seasons import SeasonService
    from app.services.settings_store import SettingsStoreService
    from app.services.shows import ShowService
    from app.services.uow import open_uow
    from app.storage import datasets_store

    try:
        load_or_create_state_key_file(config_dir)
        (config_dir / "legacy-archive.txt").write_text(
            "backup-restore drill config archive sentinel\n", encoding="utf-8"
        )

        async with open_uow() as uow:
            store = SettingsStoreService(uow)
            await store.import_legacy_if_needed(app_config.settings)
            await store.update_settings(
                values={
                    "s3_endpoint_url": s3.endpoint,
                    "s3_bucket": s3.bucket,
                    "s3_region": s3.region,
                    "s3_addressing_style": s3.addressing_style,
                },
                secrets={
                    "s3_access_key": s3.access_key,
                    "s3_secret_key": s3.secret_key,
                },
                setup_completed_at=datetime.now(UTC),
                actor="backup-restore-drill",
            )

        app_config.settings.resources_dir = work_root / "source_resources"

        async with open_uow() as uow:
            show = await ShowService(uow).create("Backup Restore Show")
            season, _count = await SeasonService(uow).create(show.id, "Season 1")
            episode = await EpisodeService(uow).create(
                show.id, "Drill Episode", season_id=season.id
            )
            person = await PersonService(uow).create(
                show.id, "Drill Person", role="host", aliases=["DP"]
            )
            async with uow.transaction():
                await uow.repository(Source).add(
                    Source(
                        episode_id=episode.id,
                        kind=SourceKind.ANGLE,
                        key="cam-0",
                        path="angles/cam-0.mp4",
                        role="program",
                        sha256="a" * 64,
                    )
                )
                user = AuthUser(
                    id=new_uuid7(),
                    oidc_issuer="https://drill.example.test",
                    oidc_subject="drill-subject",
                    email="drill@example.test",
                    name="Drill User",
                )
                await uow.repository(AuthUser).add(user)
                await uow.repository(AuthToken).add(
                    AuthToken(
                        id=new_uuid7(),
                        user_id=user.id,
                        name="drill token",
                        token_hash=hashlib.sha256(b"drill-token-value").hexdigest(),
                        scopes=["read", "write"],
                        expires_at=datetime.now(UTC) + timedelta(days=1),
                    )
                )

        font_path = _make_font_file(work_root / "source_font.ttf")
        font_bytes = font_path.read_bytes()
        async with open_uow() as uow:
            with font_path.open("rb") as handle:
                resource = await ResourceService(
                    uow, resources_dir=work_root / "source_resources"
                ).create(
                    show.id,
                    kind="font",
                    name="Drill Font",
                    upload=UploadItem(filename="Drill Font.ttf", stream=handle),
                )

        dataset_store = datasets_store(app_config.settings)
        dataset_key = "datasets/drill-workspace/analysis/edit/revisions/000001.fcproj"
        dataset_bytes = b'{"drill": "dataset"}\n'
        await dataset_store.put_stream(dataset_key, io.BytesIO(dataset_bytes))

        return {
            "show_id": str(show.id),
            "season_id": str(season.id),
            "episode_id": str(episode.id),
            "person_id": str(person.id),
            "resource_id": str(resource.id),
            "resource_storage_path": resource.storage_path,
            "resource_sha256": hashlib.sha256(font_bytes).hexdigest(),
            "resource_size_bytes": len(font_bytes),
            "dataset_key": dataset_key,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        }
    finally:
        await engine.dispose()


# ----------------------------------------------------------- restore validation


def _decrypt_settings_secrets(
    target: DbTarget, settings_key: str, expected: Mapping[str, str], wrong_key: str
) -> None:
    from app.core.settings_crypto import decrypt_secret

    with _connect(target) as connection:
        rows = connection.execute(
            "SELECT key, ciphertext FROM settings_secrets ORDER BY key"
        ).fetchall()
    stored = {str(key): str(value) for key, value in rows}
    if set(stored) != set(expected):
        raise DrillFailure(
            f"restored settings secret keys are {sorted(stored)}, expected {sorted(expected)}"
        )
    for key, plaintext in expected.items():
        if decrypt_secret(settings_key, stored[key]) != plaintext:
            raise DrillFailure(f"restored settings secret {key!r} did not decrypt to its value")
        try:
            decrypt_secret(wrong_key, stored[key])
        except Exception:  # noqa: BLE001 - wrong key must fail closed
            continue
        raise DrillFailure(
            f"restored settings secret {key!r} decrypted under the wrong settings key"
        )


def _fetch_json(url: str, *, timeout: float = 10.0) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        with contextlib.suppress(json.JSONDecodeError):
            body = json.loads(body)
        return exc.code, body


def _fetch_bytes(url: str, *, timeout: float = 30.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_process(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGTERM)
        else:  # pragma: no cover - CI/local drill runs on POSIX
            process.terminate()
        process.wait(timeout=10)
    except ProcessLookupError, subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        else:  # pragma: no cover
            process.kill()
        process.wait(timeout=5)


def _wait_for_health(
    url: str,
    process: subprocess.Popen[bytes],
    *,
    timeout_s: float = _API_TIMEOUT_S,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise DrillFailure(
                f"restored API exited before becoming healthy (code {process.returncode})"
            )
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except OSError, urllib.error.URLError:
            time.sleep(0.2)
    raise DrillFailure(f"timed out waiting for restored API at {url}")


def _tail(path: Path, *, lines: int = 120) -> str:
    if not path.is_file():
        return f"(no log at {path})"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _verify_restored_api(
    *,
    restored_database_url: str,
    restored_config_dir: Path,
    settings_key: str,
    valkey_url: str,
    expected: Mapping[str, Any],
    log_path: Path,
) -> None:
    api_port = _free_port()
    api_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONUNBUFFERED": "1",
        "DOSSIER_ENV": "dev",
        "DOSSIER_DATABASE_URL": restored_database_url,
        "DOSSIER_MIGRATION_DATABASE_URL": restored_database_url,
        "DOSSIER_CONFIG_DIR": str(restored_config_dir),
        "DOSSIER_SETTINGS_KEY": settings_key,
        "DOSSIER_VALKEY_URL": valkey_url,
    }
    api: subprocess.Popen[bytes] | None = None
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as api_out:
            api = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api_port),
                ],
                cwd=ROOT,
                env=api_env,
                stdout=api_out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        base_url = f"http://127.0.0.1:{api_port}"
        _wait_for_health(f"{base_url}/health", api)

        ready_status, ready_body = _fetch_json(f"{base_url}/readyz")
        if ready_status != 200 or not isinstance(ready_body, dict):
            raise DrillFailure(f"restored API /readyz returned {ready_status}")
        if ready_body.get("status") != "ok" or ready_body.get("checks") != {
            "database": "ok",
            "valkey": "ok",
        }:
            raise DrillFailure(f"restored API /readyz is not ok: {ready_body}")

        show_id = expected["show_id"]
        show_status, show_body = _fetch_json(f"{base_url}/api/shows/{show_id}")
        if show_status != 200 or not isinstance(show_body, dict):
            raise DrillFailure(f"restored API show lookup returned {show_status}")
        if show_body.get("name") != "Backup Restore Show":
            raise DrillFailure("restored API show name did not match the seeded show")

        list_status, list_body = _fetch_json(f"{base_url}/api/shows")
        if list_status != 200 or not isinstance(list_body, dict):
            raise DrillFailure(f"restored API show list returned {list_status}")
        if not any(item.get("id") == show_id for item in list_body.get("items", [])):
            raise DrillFailure("restored API show list did not include the seeded show")

        resource_url = f"{base_url}/api/shows/{show_id}/resources/{expected['resource_id']}/file"
        file_status, file_bytes = _fetch_bytes(resource_url)
        if file_status != 200:
            raise DrillFailure(f"restored resource file returned {file_status}")
        if hashlib.sha256(file_bytes).hexdigest() != expected["resource_sha256"]:
            raise DrillFailure("restored resource file bytes do not match the seeded digest")
        if len(file_bytes) != expected["resource_size_bytes"]:
            raise DrillFailure("restored resource file length does not match the seeded size")
    except DrillFailure as exc:
        raise DrillFailure(f"{exc}\n--- restored API log ---\n{_tail(log_path)}") from None
    except Exception as exc:  # noqa: BLE001 - surface startup failures with the log tail
        raise DrillFailure(
            f"restored API verification failed: {type(exc).__name__}: {exc}\n"
            f"--- restored API log ---\n{_tail(log_path)}"
        ) from None
    finally:
        _stop_process(api)


# --------------------------------------------------------------------- report


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _redact(text: str, secret_values: Iterable[str]) -> str:
    redacted = text
    for value in sorted({v for v in secret_values if v}, key=len, reverse=True):
        redacted = redacted.replace(value, "***")
    return redacted


def _write_report(report: Mapping[str, Any], report_path: Path | None) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")


# ----------------------------------------------------------------------- drill


def run_drill(
    *,
    database_url: str,
    valkey_url: str,
    s3_config: S3DrillConfig,
    pg_runner: PgRunner,
    report: dict[str, Any],
    log_dir: Path | None,
) -> None:
    started = datetime.now(UTC)
    report["started_at"] = started.isoformat()
    report["database"] = {"base": parse_database_url(database_url).public_dict()}
    report["object_storage"] = s3_config.public_dict()
    checks = report.setdefault("checks", [])
    stage = "setup"

    def passed(name: str) -> None:
        checks.append({"name": name, "status": "passed"})

    base_target = parse_database_url(database_url)
    if "_test" not in base_target.database:
        raise DrillConfigError("base test database name must contain _test")
    source_name, restored_name = scratch_database_names(base_target.database)
    source_target = base_target.with_database(source_name)
    restored_target = base_target.with_database(restored_name)
    source_url = database_url_with_name(database_url, source_name)
    restored_url = database_url_with_name(database_url, restored_name)
    report["database"].update(
        {
            "source": source_target.public_dict(),
            "restored": restored_target.public_dict(),
        }
    )

    settings_key = secrets.token_urlsafe(32)
    wrong_key = "wrong-" + secrets.token_urlsafe(32)
    secrets_to_redact = {
        settings_key,
        wrong_key,
        s3_config.access_key,
        s3_config.secret_key,
        base_target.password or "",
    }

    work_root = Path(tempfile.mkdtemp(prefix="dossier-backup-drill-"))
    source_config = work_root / "source_config"
    backup_config = work_root / "backup_config"
    restored_config = work_root / "restored_config"
    bucket_backup = work_root / "bucket_backup"
    dump_path = work_root / "database.dump"
    source_config.mkdir(parents=True)
    api_log_path = (
        (log_dir / "restored-api.log") if log_dir else (work_root / "logs" / "restored-api.log")
    )
    client: Any | None = None
    entries: list[BucketManifestEntry] = []

    try:
        stage = "start-object-storage"
        client = s3_client(s3_config)
        wait_for_s3(client)
        create_bucket(client, s3_config.bucket)
        passed("scratch_object_bucket_created")

        stage = "verify-pg-client-version"
        checked_server_major = server_major(base_target)
        checked_client_major = pg_client_major(pg_runner)
        require_matching_pg_major(checked_client_major, checked_server_major)
        report["pg_client"] = {
            "runner": pg_runner.mode,
            "client_major": checked_client_major,
            "server_major": checked_server_major,
        }
        passed("pg_client_matches_server_major")

        stage = "migrate-source-database"
        _configure_app_environment(source_url, source_config, settings_key)
        create_scratch_database(base_target, source_name)
        run_migrations(source_url)
        passed("source_database_migrated_to_head")
        report["database"]["alembic_head"] = capture_database_snapshot(
            source_target
        ).alembic_version

        stage = "seed-source-state"
        expected = asyncio.run(_seed_source(work_root, source_config, s3_config))
        report["seeded"] = {
            "show_id": expected["show_id"],
            "resource_id": expected["resource_id"],
            "resource_sha256": expected["resource_sha256"],
        }
        passed("source_state_seeded")

        stage = "capture-source-snapshot"
        expected_snapshot = capture_database_snapshot(source_target)
        report["database"]["snapshot"] = snapshot_public_dict(expected_snapshot)
        passed("source_database_snapshot_captured")

        stage = "backup-config-directory"
        shutil.copytree(source_config, backup_config)
        expected_config = tree_digest(source_config)
        config_problems = compare_trees(expected_config, tree_digest(backup_config))
        if config_problems:
            raise DrillFailure("config backup mismatch: " + "; ".join(config_problems))
        report["config_files"] = len(expected_config)
        passed("config_directory_backed_up")

        stage = "backup-object-storage"
        entries = backup_bucket_objects(client, s3_config.bucket, bucket_backup)
        if not entries:
            raise DrillFailure("object storage backup found no objects to restore")
        keys = sorted(entry.key for entry in entries)
        if expected["resource_storage_path"] not in keys:
            raise DrillFailure("resource blob was not present in the bucket backup")
        report["object_storage"].update(
            {
                "objects": len(entries),
                "bytes": sum(entry.size for entry in entries),
            }
        )
        passed("object_storage_backed_up")

        stage = "backup-database"
        pg_dump_database(pg_runner, source_target, dump_path)
        if not dump_path.is_file() or dump_path.stat().st_size == 0:
            raise DrillFailure("pg_dump produced an empty archive")
        archive_list = pg_list_dump_archive(pg_runner, source_target, dump_path)
        if "settings_secrets" not in archive_list or "show_resource" not in archive_list:
            raise DrillFailure("pg_restore --list did not include the expected tables")
        report["database"]["dump_bytes"] = dump_path.stat().st_size
        passed("database_dump_created_and_listable")

        stage = "simulate-loss"
        drop_scratch_database(base_target, source_name)
        if database_exists(base_target, source_name):
            raise DrillFailure("source database still exists after simulated loss")
        passed("source_database_dropped")
        delete_bucket_verified(client, s3_config.bucket)
        passed("source_object_bucket_deleted")
        shutil.rmtree(source_config)
        if source_config.exists():
            raise DrillFailure("source config directory still exists after simulated loss")
        passed("source_config_directory_removed")

        stage = "restore-object-storage"
        create_bucket(client, s3_config.bucket)
        if not bucket_is_empty(client, s3_config.bucket):
            raise DrillFailure("recreated object bucket is not empty")
        restore_bucket_objects(client, s3_config.bucket, bucket_backup, entries)
        restored_entries = read_bucket_manifest(client, s3_config.bucket)
        bucket_problems = compare_bucket_manifests(entries, restored_entries)
        if bucket_problems:
            raise DrillFailure("restored bucket mismatch: " + "; ".join(bucket_problems))
        passed("object_storage_restored_and_verified")

        stage = "restore-config-directory"
        shutil.copytree(backup_config, restored_config)
        config_problems = compare_trees(expected_config, tree_digest(restored_config))
        if config_problems:
            raise DrillFailure("restored config mismatch: " + "; ".join(config_problems))
        passed("config_directory_restored_and_verified")

        stage = "restore-database"
        create_scratch_database(base_target, restored_name)
        pg_restore_database(pg_runner, restored_target, dump_path)
        passed("database_restore_completed")

        stage = "verify-restored-database"
        restored_snapshot = capture_database_snapshot(restored_target)
        database_problems = compare_database_snapshots(expected_snapshot, restored_snapshot)
        if database_problems:
            raise DrillFailure("restored database mismatch: " + "; ".join(database_problems))
        passed("restored_database_snapshot_matches_source")

        stage = "verify-restored-settings-secrets"
        _decrypt_settings_secrets(
            restored_target,
            settings_key,
            {
                "s3_access_key": s3_config.access_key,
                "s3_secret_key": s3_config.secret_key,
            },
            wrong_key,
        )
        passed("restored_settings_secrets_decrypt_and_reject_wrong_key")

        stage = "boot-restored-api"
        _verify_restored_api(
            restored_database_url=restored_url,
            restored_config_dir=restored_config,
            settings_key=settings_key,
            valkey_url=valkey_url,
            expected=expected,
            log_path=api_log_path,
        )
        passed("restored_api_health_readyz_and_reads_verified")

        report["status"] = "passed"
    except DrillConfigError:
        raise
    except DrillFailure as exc:
        report["status"] = "failed"
        report["error"] = f"{stage}: {_redact(str(exc), secrets_to_redact)}"
        raise
    except Exception as exc:  # noqa: BLE001 - record a sanitized failure
        report["status"] = "failed"
        report["error"] = f"{stage}: {type(exc).__name__}: {_redact(str(exc), secrets_to_redact)}"
        raise DrillFailure(report["error"]) from None
    finally:
        cleanup_errors: list[str] = []
        databases_removed = False
        try:
            drop_scratch_database(base_target, source_name)
            drop_scratch_database(base_target, restored_name)
            databases_removed = not database_exists(base_target, source_name) and not (
                database_exists(base_target, restored_name)
            )
            if not databases_removed:
                cleanup_errors.append("scratch databases still exist")
        except Exception as exc:  # noqa: BLE001 - record cleanup failure
            cleanup_errors.append(f"database cleanup failed: {type(exc).__name__}")
        bucket_removed = client is None
        if client is not None:
            try:
                delete_bucket_verified(client, s3_config.bucket)
                bucket_removed = True
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(f"bucket cleanup failed: {type(exc).__name__}")
        shutil.rmtree(work_root, ignore_errors=True)
        workdir_removed = not work_root.exists()
        if not workdir_removed:
            cleanup_errors.append("work directory still exists")
        cleanup_ok = not cleanup_errors
        report["cleanup"] = {
            "databases_removed": databases_removed,
            "bucket_removed": bucket_removed,
            "workdir_removed": workdir_removed,
            "ok": cleanup_ok,
        }
        if cleanup_errors:
            report["cleanup"]["errors"] = cleanup_errors[:3]
            report["status"] = "failed"
            previous = report.get("error")
            report["error"] = (
                (previous + "; " if previous else "") + "cleanup: " + "; ".join(cleanup_errors)
            )
        report["finished_at"] = datetime.now(UTC).isoformat()

    if report.get("status") != "passed":  # pragma: no cover - defensive
        raise DrillFailure(str(report.get("error") or "drill failed"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=os.environ.get(DATABASE_URL_ENV, DEFAULT_DATABASE_URL),
        help="disposable PostgreSQL admin/base URL whose name contains _test",
    )
    parser.add_argument(
        "--valkey-url",
        default=os.environ.get("DOSSIER_VALKEY_URL", DEFAULT_VALKEY_URL),
    )
    parser.add_argument(
        "--pg-docker-image",
        default=os.environ.get(PG_DOCKER_IMAGE_ENV),
        help=(
            "container image whose pg_dump/pg_restore are used (takes precedence "
            "over host binaries)"
        ),
    )
    parser.add_argument(
        "--pg-bin-dir",
        default=os.environ.get(PG_BIN_DIR_ENV),
        help="directory containing pg_dump and pg_restore",
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="keep the restored API log here for evidence/debugging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        database_url = require_drill_database_url(args.database_url)
        valkey_url = require_valkey_url(args.valkey_url)
        s3_config = require_drill_s3_config()
        pg_runner = resolve_pg_runner(
            pg_docker_image=args.pg_docker_image,
            pg_bin_dir=args.pg_bin_dir,
        )
    except DrillConfigError as exc:
        print(f"BACKUP/RESTORE DRILL CONFIG ERROR: {exc}", file=sys.stderr)
        return _EXIT_CONFIG

    report: dict[str, Any] = {
        "tool": "tools/backup_restore/run_drill.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
        "status": "failed",
    }
    try:
        run_drill(
            database_url=database_url,
            valkey_url=valkey_url,
            s3_config=s3_config,
            pg_runner=pg_runner,
            report=report,
            log_dir=args.log_dir,
        )
    except DrillConfigError as exc:
        print(f"BACKUP/RESTORE DRILL CONFIG ERROR: {exc}", file=sys.stderr)
        report["status"] = "failed"
        report["error"] = str(exc)
        _write_report(report, args.report)
        return _EXIT_CONFIG
    except DrillFailure as exc:
        print(f"BACKUP/RESTORE DRILL FAILED: {exc}", file=sys.stderr)
        _write_report(report, args.report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return _EXIT_FAILURE
    except Exception as exc:  # noqa: BLE001 - never leak an unhandled traceback/secret
        report["status"] = "failed"
        report["error"] = f"unexpected {type(exc).__name__}: {exc}"
        print(
            f"BACKUP/RESTORE DRILL FAILED: unexpected {type(exc).__name__}: {exc}", file=sys.stderr
        )
        _write_report(report, args.report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return _EXIT_FAILURE

    _write_report(report, args.report)
    print("BACKUP/RESTORE DRILL PASSED")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
