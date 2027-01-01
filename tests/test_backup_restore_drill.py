"""Fail-closed guard and verification-helper tests for the backup/restore drill."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRILL = ROOT / "tools" / "backup_restore" / "run_drill.py"
NON_TEST_URL = "postgresql+psycopg://dossier:db-sentinel-pw@127.0.0.1:59999/dossier"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure module/subprocess/file checks; skip conftest's PG migration."""


@pytest.fixture(scope="module")
def drill() -> ModuleType:
    spec = importlib.util.spec_from_file_location("backup_restore_drill", DRILL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.delenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", raising=False)
    for name in (
        "DOSSIER_DRILL_S3_ENDPOINT_URL",
        "DOSSIER_DRILL_S3_ACCESS_KEY",
        "DOSSIER_DRILL_S3_SECRET_KEY",
        "DOSSIER_DRILL_PG_DOCKER_IMAGE",
        "DOSSIER_DRILL_PG_BIN_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    env = os.environ.copy()
    env.pop("DOSSIER_TEST_ALLOW_DESTRUCTIVE", None)
    for name in list(env):
        if name.startswith("DOSSIER_DRILL_"):
            env.pop(name, None)
    return env


def _run_drill(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    typed_args: list[Any] = [sys.executable, str(DRILL), *args]
    return subprocess.run(typed_args, capture_output=True, text=True, env=env, check=False)


def test_guard_rejects_non_disposable_database_without_echoing_credentials(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValueError) as caught:
        drill.require_drill_database_url(NON_TEST_URL)
    message = str(caught.value)
    assert "_test" in message
    assert "db-sentinel-pw" not in message


def test_guard_allows_explicit_destructive_override(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", "1")
    assert drill.require_drill_database_url(NON_TEST_URL).startswith("postgresql")
    monkeypatch.delenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", raising=False)
    with pytest.raises(ValueError):
        drill.require_drill_database_url(NON_TEST_URL)


def test_cli_rejects_non_test_database_before_any_other_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _clean_env(monkeypatch)
    result = _run_drill(["--database-url", NON_TEST_URL], env)
    output = result.stdout + result.stderr
    assert result.returncode == 2
    assert "_test" in output
    assert "db-sentinel-pw" not in output
    assert "DOSSIER_DRILL_S3_" not in output


def test_missing_s3_config_fails_closed(drill: ModuleType) -> None:
    with pytest.raises(ValueError) as caught:
        drill.require_drill_s3_config(environ={})
    message = str(caught.value)
    for name in (
        "DOSSIER_DRILL_S3_ENDPOINT_URL",
        "DOSSIER_DRILL_S3_ACCESS_KEY",
        "DOSSIER_DRILL_S3_SECRET_KEY",
    ):
        assert name in message


def test_s3_endpoint_must_be_loopback(drill: ModuleType) -> None:
    with pytest.raises(ValueError) as caught:
        drill.require_drill_s3_config(
            environ={
                "DOSSIER_DRILL_S3_ENDPOINT_URL": "https://s3.example.test:9000",
                "DOSSIER_DRILL_S3_ACCESS_KEY": "access-sentinel",
                "DOSSIER_DRILL_S3_SECRET_KEY": "secret-sentinel",
            }
        )
    message = str(caught.value)
    assert "loopback" in message
    assert "secret-sentinel" not in message
    assert "access-sentinel" not in message


def test_cli_missing_s3_config_fails_closed_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _clean_env(monkeypatch)
    result = _run_drill(
        [
            "--database-url",
            "postgresql+psycopg://dossier:pw@127.0.0.1:59999/dossier_test",
            "--valkey-url",
            "redis://127.0.0.1:59998/0",
        ],
        env,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 2
    assert "object storage drill configuration is incomplete" in output
    assert "DOSSIER_DRILL_S3_ENDPOINT_URL" in output
    assert "BACKUP/RESTORE DRILL PASSED" not in output


def test_missing_pg_tools_fails_closed_without_docker_image(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drill.shutil, "which", lambda _name: None)
    with pytest.raises(ValueError) as caught:
        drill.resolve_pg_runner(pg_docker_image=None, pg_bin_dir=None)
    message = str(caught.value)
    assert "pg_dump" in message and "pg_restore" in message
    assert "docker" in message


def test_pg_docker_image_requires_docker_binary(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drill.shutil, "which", lambda _name: None)
    with pytest.raises(ValueError) as caught:
        drill.resolve_pg_runner(pg_docker_image="postgres:19-alpine", pg_bin_dir=None)
    assert "docker" in str(caught.value)


def test_pg_runner_uses_docker_when_binaries_are_absent(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        drill.shutil,
        "which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )
    runner = drill.resolve_pg_runner(pg_docker_image="postgres:19-alpine", pg_bin_dir=None)
    assert runner.mode == "docker"
    assert runner.docker_image == "postgres:19-alpine"


def test_pg_docker_image_takes_precedence_over_host_binaries(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def which(name: str) -> str | None:
        if name in {"pg_dump", "pg_restore"}:
            return f"/usr/bin/{name}"
        if name == "docker":
            return "/usr/bin/docker"
        return None

    monkeypatch.setattr(drill.shutil, "which", which)
    runner = drill.resolve_pg_runner(pg_docker_image="postgres:19-alpine", pg_bin_dir=None)
    assert runner.mode == "docker"
    assert runner.docker_image == "postgres:19-alpine"


def test_pg_runner_uses_host_binaries_without_explicit_docker_image(
    drill: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        drill.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"pg_dump", "pg_restore"} else None,
    )
    runner = drill.resolve_pg_runner(pg_docker_image=None, pg_bin_dir=None)
    assert runner.mode == "direct"
    assert runner.pg_dump == "/usr/bin/pg_dump"
    assert runner.pg_restore == "/usr/bin/pg_restore"


def test_pg_client_major_is_parsed_and_must_match_server_major(drill: ModuleType) -> None:
    assert drill.parse_pg_client_major("pg_dump (PostgreSQL) 19.0\n") == 19
    assert drill.parse_pg_client_major("pg_dump (PostgreSQL) 18.7 (Ubuntu 18.7-1)\n") == 18
    assert drill.require_matching_pg_major(19, 19) is None
    with pytest.raises(drill.DrillFailure) as caught:
        drill.require_matching_pg_major(18, 19)
    message = str(caught.value)
    assert "client major 18" in message
    assert "server major 19" in message
    assert "--pg-docker-image" in message


def test_pg_command_args_never_include_password_and_use_env(drill: ModuleType) -> None:
    target = drill.DbTarget(
        host="127.0.0.1",
        port=15432,
        user="dossier",
        password="db-sentinel-pw",
        database="dossier_test",
        params=(("sslmode", "disable"),),
    )
    for args in (
        drill.build_pg_dump_args(target, "/work/database.dump"),
        drill.build_pg_restore_args(target, "/work/database.dump"),
    ):
        assert "db-sentinel-pw" not in " ".join(args)
        assert "--no-password" in args
    env = drill._pg_query_env(target)
    assert env["PGPASSWORD"] == "db-sentinel-pw"
    assert env["PGSSLMODE"] == "disable"


def test_snapshot_comparison_detects_schema_data_and_alembic_drift(
    drill: ModuleType,
) -> None:
    expected = drill.DatabaseSnapshot(
        alembic_version="0026",
        extensions=("plpgsql", "vector"),
        tables=(("show", 1), ("episode", 2)),
        checksums=(("show", "aaa"), ("episode", "bbb")),
        constraints=("show_pkey:p:PRIMARY KEY (id)",),
    )
    assert drill.compare_database_snapshots(expected, expected) == []

    assert drill.compare_database_snapshots(
        expected,
        drill.DatabaseSnapshot(
            alembic_version="0025",
            extensions=expected.extensions,
            tables=expected.tables,
            checksums=expected.checksums,
            constraints=expected.constraints,
        ),
    )
    changes = drill.compare_database_snapshots(
        expected,
        drill.DatabaseSnapshot(
            alembic_version="0025",
            extensions=("plpgsql",),
            tables=(("show", 2), ("episode", 2), ("season", 1)),
            checksums=(("show", "changed"), ("episode", "bbb")),
            constraints=("other:p:CHECK (true)",),
        ),
    )
    joined = " | ".join(changes)
    assert "alembic_version" in joined
    assert "extensions" in joined
    assert "show row count" in joined
    assert "unexpected table season" in joined
    assert "show row checksum" in joined
    assert "constraints differ" in joined


def test_bucket_manifest_comparison_detects_missing_extra_and_corrupt(
    drill: ModuleType,
) -> None:
    entry = drill.BucketManifestEntry(key="a/font.ttf", size=12, sha256="abc")
    other = drill.BucketManifestEntry(key="datasets/x", size=3, sha256="def")
    assert drill.compare_bucket_manifests([entry, other], [entry, other]) == []
    problems = drill.compare_bucket_manifests(
        [entry, other],
        [
            drill.BucketManifestEntry(key="a/font.ttf", size=13, sha256="bad"),
            drill.BucketManifestEntry(key="extra", size=1, sha256="x"),
        ],
    )
    joined = " | ".join(problems)
    assert "missing object datasets/x" in joined
    assert "unexpected object extra" in joined
    assert "size is 13" in joined
    assert "sha256 differs" in joined


def test_tree_digest_and_compare_detects_config_drift(drill: ModuleType, tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "oidc_state.key").write_bytes(b"0123456789abcdef0123456789abcdef")
    expected = drill.tree_digest(source)
    assert drill.compare_trees(expected, expected) == []

    changed = tmp_path / "changed"
    changed.mkdir()
    (changed / "oidc_state.key").write_bytes(b"x" * 32)
    (changed / "extra.txt").write_text("extra", encoding="utf-8")
    problems = drill.compare_trees(expected, drill.tree_digest(changed))
    joined = " | ".join(problems)
    assert "oidc_state.key digest differs" in joined
    assert "unexpected config file extra.txt" in joined


def test_scratch_database_names_are_unique_and_test_marked(drill: ModuleType) -> None:
    first = drill.scratch_database_names("dossier_test")
    second = drill.scratch_database_names("dossier_test")
    assert first != second
    for name in (*first, *second):
        assert "_test" in name
        assert len(name) <= 63
    with pytest.raises(ValueError):
        drill.scratch_database_names("dossier")
    with pytest.raises(ValueError):
        drill.scratch_database_names("a" * 60 + "_test")


def test_redact_hides_all_known_secret_values(drill: ModuleType) -> None:
    text = "failed for key-one and key-two with pw-one"
    redacted = drill._redact(text, ["key-one", "key-two", "pw-one"])
    assert "key-one" not in redacted
    assert "key-two" not in redacted
    assert "pw-one" not in redacted
    assert redacted.count("***") == 3


def test_report_is_sanitized_json(drill: ModuleType, tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    drill._write_report({"status": "passed", "checks": []}, target)
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "passed",
        "checks": [],
    }
