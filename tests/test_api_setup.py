"""First-run setup wizard: token/loopback guards, probe, completion writes,
lockout, pre-setup gating, and the trusted-host allowlist.

All S3 probing is stubbed at the service client-builder seam - no real
endpoint is contacted. Persisted settings/secrets/setup marker live in the
disposable PostgreSQL test database; each test resets the three settings
tables to an incomplete, legacy-import-marked state and restores the suite
baseline afterwards.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from starlette.websockets import WebSocketDisconnect

from app.api import health as health_module
from app.api.health import get_health_probes
from app.api.setup import reset_setup_token_attempts
from app.config import Settings, settings
from app.core.settings_crypto import decrypt_secret, encrypt_secret
from app.core.settings_runtime import reset_runtime_settings_state
from app.main import app
from app.services import setup as setup_service
from app.services.health import HealthProbes
from app.services.model_download import ARTIFACTS, ModelDownloadError
from app.storage import ObjectHead, resolve_s3_config
from tests.conftest import TEST_DATABASE_URL, _seed_baseline_settings_row

BASE_COMPLETE_MARKER = "2026-01-01T00:00:00+00:00"


def _sync_conn_engine():  # noqa: ANN202 - test helper
    return create_engine(TEST_DATABASE_URL, poolclass=NullPool)


def _db_state() -> dict[str, Any]:
    engine = _sync_conn_engine()
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT revision, setup_completed_at, legacy_imported_at "
                    "FROM settings_state WHERE id = 1"
                )
            ).one()
            return {
                "revision": row[0],
                "setup_completed_at": row[1],
                "legacy_imported_at": row[2],
            }
    finally:
        engine.dispose()


def _db_values() -> dict[str, Any]:
    engine = _sync_conn_engine()
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT key, value FROM settings_values ORDER BY key")
            ).all()
            return {str(row[0]): row[1] for row in rows}
    finally:
        engine.dispose()


def _db_secrets() -> dict[str, str]:
    engine = _sync_conn_engine()
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text("SELECT key, ciphertext FROM settings_secrets ORDER BY key")
            ).all()
            return {str(row[0]): str(row[1]) for row in rows}
    finally:
        engine.dispose()


def _bump_state(**fields: Any) -> None:
    assignments = ["revision = revision + 1", "updated_at = now()"]
    params: dict[str, Any] = {}
    for name, value in fields.items():
        assignments.append(f"{name} = :{name}")
        params[name] = value
    engine = _sync_conn_engine()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(f"UPDATE settings_state SET {', '.join(assignments)} WHERE id = 1"),
                params,
            )
    finally:
        engine.dispose()


def _seed_setup_state(
    *,
    values: dict[str, Any] | None = None,
    secrets: dict[str, str] | None = None,
    setup_completed_at: Any = None,
) -> None:
    key = settings.settings_key
    engine = _sync_conn_engine()
    try:
        with engine.begin() as connection:
            for name, value in (values or {}).items():
                connection.execute(
                    text(
                        "INSERT INTO settings_values (key, value, updated_by) "
                        "VALUES (:key, CAST(:value AS jsonb), 'test') "
                        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, "
                        "updated_at = now()"
                    ),
                    {"key": name, "value": json.dumps(value)},
                )
            for name, plaintext in (secrets or {}).items():
                ciphertext = encrypt_secret(key, plaintext)
                connection.execute(
                    text(
                        "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
                        "VALUES (:key, :ciphertext, 'test') "
                        "ON CONFLICT (key) DO UPDATE SET ciphertext = EXCLUDED.ciphertext, "
                        "updated_at = now()"
                    ),
                    {"key": name, "ciphertext": ciphertext},
                )
            connection.execute(
                text(
                    "UPDATE settings_state SET revision = revision + 1, "
                    "setup_completed_at = :marker, updated_at = now() WHERE id = 1"
                ),
                {"marker": setup_completed_at},
            )
    finally:
        engine.dispose()


def _set_setting_value(name: str, value: Any) -> None:
    engine = _sync_conn_engine()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO settings_values (key, value, updated_by) "
                    "VALUES (:key, CAST(:value AS jsonb), 'test') "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, "
                    "updated_at = now()"
                ),
                {"key": name, "value": json.dumps(value)},
            )
            connection.execute(
                text(
                    "UPDATE settings_state SET revision = revision + 1, updated_at = now() "
                    "WHERE id = 1"
                )
            )
    finally:
        engine.dispose()


@pytest.fixture(autouse=True)
def isolated_settings_store() -> Any:
    _seed_baseline_settings_row(TEST_DATABASE_URL, setup_complete=False, legacy_imported=True)
    reset_runtime_settings_state()
    yield
    _seed_baseline_settings_row(TEST_DATABASE_URL, setup_complete=True, legacy_imported=True)
    reset_runtime_settings_state()


ACCESS_SENTINEL = "AKIA-SENTINEL-ACCESS-VALUE"
SECRET_SENTINEL = "SECRET-SENTINEL-VALUE-xyz"

PAYLOAD = {
    "s3_endpoint_url": "https://s3.example.test:9000",
    "s3_bucket": "media-bucket",
    "s3_region": "us-east-1",
    "s3_addressing_style": "path",
    "s3_access_key": ACCESS_SENTINEL,
    "s3_secret_key": SECRET_SENTINEL,
}


class EndpointConnectionError(Exception):
    """Stand-in with the botocore class name the classifier keys on."""


class FakeS3Error(Exception):
    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"provider failure leaked {SECRET_SENTINEL}")
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class FakeS3Client:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.head_bucket_calls: list[str] = []

    def head_bucket(self, *, Bucket: str) -> dict[str, Any]:
        self.head_bucket_calls.append(Bucket)
        if self.error is not None:
            raise self.error
        return {}


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
        "DOSSIER_S3_REGION",
        "DOSSIER_S3_ADDRESSING_STYLE",
        "DOSSIER_S3_ACCESS_KEY_FILE",
        "DOSSIER_S3_SECRET_KEY_FILE",
        "DOSSIER_TRUSTED_HOSTS",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(settings, "config_dir", tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def stub_model_download(monkeypatch: pytest.MonkeyPatch):
    """Stub the model-download seam to succeed instantly and reset state.

    Completion awaits the download, so without this every complete-flow
    test would try real network/S3; with it they stay deterministic and
    synchronous (marker assertions right after the POST still hold).
    """

    async def _download_ok(_config: object = None) -> None:
        return None

    setup_service.reset_model_download_state()
    monkeypatch.setattr(setup_service, "_run_model_download", _download_ok)
    yield
    setup_service.reset_model_download_state()


@pytest.fixture(autouse=True)
def reset_token_attempt_budget():
    """Reset per-boot token state and the attempt budget per test.

    ``reset_setup_token_state`` is the restart simulation: it clears the
    in-memory token and the invalidation latch exactly as a fresh process
    would, so each test starts tokenless (mint-on-first-need).
    """

    reset_setup_token_attempts()
    setup_service.reset_setup_token_state()
    yield
    reset_setup_token_attempts()
    setup_service.reset_setup_token_state()


@pytest.fixture
async def client(config_dir: Path) -> AsyncIterator[AsyncClient]:
    # base_url host is localhost, so setup routes see a loopback Host.
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as http_client:
        yield http_client


def _token() -> str:
    """The current per-boot token, minted on first need."""

    token = setup_service.get_or_create_setup_token()
    assert token
    return token


def _stub_probe(monkeypatch: pytest.MonkeyPatch, error: BaseException | None) -> FakeS3Client:
    fake = FakeS3Client(error)
    monkeypatch.setattr(setup_service, "build_s3_client", lambda **kwargs: fake)
    return fake


def _assert_secret_free(*texts: str) -> None:
    for value in texts:
        assert ACCESS_SENTINEL not in value
        assert SECRET_SENTINEL not in value


async def _complete(client: AsyncClient, config_dir: Path, **overrides: Any) -> Any:
    payload = {**PAYLOAD, **overrides}
    return await client.post(
        "/setup/complete",
        json=payload,
        headers={"X-Setup-Token": _token()},
    )


def test_trusted_hosts_parsing_defaults_and_persisted_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = Settings(config_dir=tmp_path)
    # Loopback is always trusted, whatever the configured list says.
    assert "localhost" in defaults.trusted_host_set
    assert "127.0.0.1" in defaults.trusted_host_set

    csv = Settings(config_dir=tmp_path, trusted_hosts="nas.local, Example.COM:8000")
    assert csv.trusted_hosts == ["nas.local", "Example.COM:8000"]
    assert "nas.local" in csv.trusted_host_set
    assert "example.com" in csv.trusted_host_set

    listed = Settings(config_dir=tmp_path, trusted_hosts=["only.example.com"])
    assert listed.trusted_hosts == ["only.example.com"]
    # Loopback always permitted on top of an operator-pinned list.
    assert "localhost" in listed.trusted_host_set

    monkeypatch.setenv("DOSSIER_TRUSTED_HOSTS", "env-host.example.com,other.local")
    from_env = Settings(config_dir=tmp_path)
    assert "env-host.example.com" not in from_env.trusted_host_set
    explicit_hosts = Settings(config_dir=tmp_path, trusted_hosts="env-host.example.com,other.local")
    assert "env-host.example.com" in explicit_hosts.trusted_host_set
    monkeypatch.delenv("DOSSIER_TRUSTED_HOSTS")

    # Settings never reads the archived file directly (PostgreSQL is the live
    # layer); the one-time legacy importer can migrate trusted hosts once.
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trusted_hosts": ["evil.example.com"],
                "s3_bucket": "kept",
            }
        ),
        encoding="utf-8",
    )
    from_file = Settings(config_dir=tmp_path)
    assert "evil.example.com" not in from_file.trusted_host_set
    assert from_file.s3_bucket == ""
    from app.core.settings_legacy import gather_legacy_sources

    sources = gather_legacy_sources(from_file)
    assert sources.values["trusted_hosts"] == ["evil.example.com"]
    assert sources.values["s3_bucket"] == "kept"


async def test_status_pre_setup_is_secret_free_and_tokenless(
    client: AsyncClient, config_dir: Path
) -> None:
    response = await client.get("/setup/status")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["setup_complete"] is False
    assert body["s3_configured"] is False
    assert body["s3_endpoint_url"] is None
    assert body["s3_bucket"] is None
    assert body["access_key_present"] is False
    assert body["secret_key_present"] is False
    _assert_secret_free(response.text)
    # First need mints the per-boot token in memory; no token file is
    # ever created on the config volume.
    token = setup_service.get_or_create_setup_token()
    assert token
    assert setup_service.setup_token_matches(token) is True
    assert not (config_dir / "setup.token").exists()


async def test_status_requires_loopback_host_while_incomplete(
    client: AsyncClient, config_dir: Path
) -> None:
    _set_setting_value("trusted_hosts", ["nas.local"])
    reset_runtime_settings_state()

    response = await client.get("/setup/status", headers={"Host": "nas.local:8000"})

    assert response.status_code == 403


def test_setup_token_mints_on_first_need_logged_once_no_file(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = Settings(config_dir=tmp_path)
    assert setup_service.setup_token_matches("anything") is False

    # Alembic's fileConfig disables loggers created at collection time
    # (see tests/test_logging.py); re-enable this one for the capture.
    setup_logger = logging.getLogger("dossier.setup")
    was_disabled = setup_logger.disabled
    setup_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.setup"):
            token = setup_service.get_or_create_setup_token()
            # Stable across calls: the same per-boot token, never re-minted
            # away and never re-logged.
            assert setup_service.get_or_create_setup_token() == token
            assert setup_service.ensure_token_when_incomplete(config) == token
    finally:
        setup_logger.disabled = was_disabled

    assert token
    mint_logs = [r.getMessage() for r in caplog.records if "setup_token=" in r.getMessage()]
    assert mint_logs == [f"setup_token={token}"]
    assert setup_service.setup_token_matches(token) is True
    assert not (tmp_path / "setup.token").exists()


def test_setup_token_ignores_stale_token_file_and_reset_mints_fresh(
    tmp_path: Path,
) -> None:
    # A token file left on the volume by an older version is ignored: the
    # per-boot token is minted in memory and never read from disk.
    stale = tmp_path / "setup.token"
    stale.write_text("stale-file-token\n", encoding="utf-8")

    token = _token()
    assert token != "stale-file-token"
    assert setup_service.setup_token_matches("stale-file-token") is False
    assert setup_service.setup_token_matches(token) is True
    assert stale.read_text(encoding="utf-8").strip() == "stale-file-token"

    # The test-only reset simulates a restart: a fresh token is minted and
    # the previous boot's token no longer matches.
    setup_service.reset_setup_token_state()
    fresh = _token()
    assert fresh != token
    assert setup_service.setup_token_matches(token) is False
    assert setup_service.setup_token_matches(fresh) is True


def test_token_not_minted_when_setup_state_unavailable_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = Settings(config_dir=tmp_path)

    def _unavailable(self: Settings) -> bool:
        raise ValueError("settings store is unavailable")

    # Simulate an unreadable persisted setup state: the live property fails
    # closed with ValueError.
    monkeypatch.setattr(Settings, "setup_complete", property(_unavailable))

    # Alembic's fileConfig disables loggers created at collection time
    # (see tests/test_logging.py); re-enable this one for the capture.
    setup_logger = logging.getLogger("dossier.setup")
    was_disabled = setup_logger.disabled
    setup_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.setup"):
            result = setup_service.ensure_token_when_incomplete(config)
    finally:
        setup_logger.disabled = was_disabled

    # Fail closed: no mint (hence no ``setup_token=`` log), and a warning
    # names the failure (never a token/value).
    assert result is None
    assert "setup_token=" not in caplog.text
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings
    assert "persisted setup state is unavailable" in caplog.text
    assert setup_service.setup_token_matches("anything") is False


async def test_non_ascii_setup_token_header_is_403_not_500(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    _token()
    assert setup_service.setup_token_matches("tökén-€") is False

    # Bytes on the wire: starlette decodes latin-1, so the service sees
    # the non-ASCII str that used to crash compare_digest.
    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": "tökén".encode("latin-1")},  # type: ignore[dict-item]
    )

    assert response.status_code == 403, response.text
    _assert_secret_free(response.text)


async def test_token_required_and_wrong_token_forbidden(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    missing = await client.post("/setup/test-s3", json=PAYLOAD)
    wrong = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": "not-the-token"},
    )
    complete_missing = await client.post("/setup/complete", json=PAYLOAD)

    for response in (missing, wrong, complete_missing):
        assert response.status_code == 403, response.text
    _assert_secret_free(missing.text, wrong.text, complete_missing.text)


async def _post_test_s3_wrong_token(client: AsyncClient, count: int) -> None:
    for _ in range(count):
        response = await client.post(
            "/setup/test-s3",
            json=PAYLOAD,
            headers={"X-Setup-Token": "wrong-token-guess"},
        )
        assert response.status_code == 403, response.text


async def test_setup_token_budget_invalidates_token_after_ten_failures(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_probe(monkeypatch, None)
    token = _token()

    # Alembic's fileConfig disables loggers created at collection time
    # (see tests/test_logging.py); re-enable this one for the capture.
    setup_logger = logging.getLogger("dossier.setup")
    was_disabled = setup_logger.disabled
    setup_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.setup"):
            await _post_test_s3_wrong_token(client, 10)
    finally:
        setup_logger.disabled = was_disabled

    # Budget exhausted: the per-boot token is invalidated in memory and
    # the latch blocks re-minting in this process; failures are
    # audit-logged by count only - neither the stored token nor the guess
    # is logged by the budget path (the mint log happened before capture).
    assert setup_service.setup_token_matches(token) is False
    assert setup_service.get_or_create_setup_token() is None
    assert not (config_dir / "setup.token").exists()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings
    assert token not in caplog.text
    assert "wrong-token-guess" not in caplog.text
    _assert_secret_free(caplog.text)

    # Fail closed: even the (now invalidated) correct token is rejected,
    # and guarded requests still do not re-mint it in this process.
    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )
    assert response.status_code == 403, response.text
    assert setup_service.get_or_create_setup_token() is None
    _assert_secret_free(response.text)

    # Restart simulation: the test-only reset clears the latch (and the
    # attempt budget, as a fresh process would), so a new token is minted
    # and works; the invalidated boot's token stays dead.
    setup_service.reset_setup_token_state()
    reset_setup_token_attempts()
    fresh = _token()
    assert fresh != token
    assert setup_service.setup_token_matches(token) is False
    recovered = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": fresh},
    )
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["ok"] is True
    _assert_secret_free(recovered.text)


async def test_correct_setup_token_works_after_failures_under_budget(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    token = _token()

    await _post_test_s3_wrong_token(client, 9)
    assert setup_service.setup_token_matches(token) is True
    assert not (config_dir / "setup.token").exists()

    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )
    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    _assert_secret_free(response.text)


async def test_setup_token_failure_counter_resets_on_success(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    token = _token()

    await _post_test_s3_wrong_token(client, 9)
    ok = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )
    assert ok.status_code == 200, ok.text

    # Without the success reset these would cross the cumulative budget
    # and invalidate the token; the correct token must still work.
    await _post_test_s3_wrong_token(client, 9)
    assert setup_service.setup_token_matches(token) is True
    again = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )
    assert again.status_code == 200, again.text
    _assert_secret_free(ok.text, again.text)


async def test_setup_token_failure_counter_resets_on_new_token(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    first_token = _token()

    await _post_test_s3_wrong_token(client, 9)

    # A new per-boot token (restart simulation via the test-only reset,
    # deliberately WITHOUT resetting the attempt budget) restarts the
    # budget via the fingerprint change: without it the next failure
    # would cross the cumulative budget and invalidate the new token.
    setup_service.reset_setup_token_state()
    rotated = _token()
    assert rotated != first_token
    await _post_test_s3_wrong_token(client, 9)
    assert setup_service.setup_token_matches(rotated) is True
    assert not (config_dir / "setup.token").exists()

    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": rotated},
    )
    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    _assert_secret_free(response.text)


async def test_non_loopback_host_on_setup_post_forbidden(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_setting_value("trusted_hosts", ["nas.local"])
    reset_runtime_settings_state()
    _stub_probe(monkeypatch, None)

    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"Host": "nas.local:8000", "X-Setup-Token": _token()},
    )

    assert response.status_code == 403
    _assert_secret_free(response.text)


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (None, None),
        (FakeS3Error("NoSuchBucket", 404), "bucket_not_found"),
        (FakeS3Error("AccessDenied", 403), "access_denied"),
        (FakeS3Error("InvalidRequest", 400), "invalid_request"),
        (EndpointConnectionError(f"dial failed {SECRET_SENTINEL}"), "unreachable"),
    ],
)
async def test_test_s3_stubbed_probe_outcomes(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException | None,
    expected_code: str | None,
) -> None:
    fake = _stub_probe(monkeypatch, error)

    response = await client.post(
        "/setup/test-s3",
        json=PAYLOAD,
        headers={"X-Setup-Token": _token()},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is (expected_code is None)
    assert body["error_code"] == expected_code
    assert fake.head_bucket_calls == ["media-bucket"]
    _assert_secret_free(response.text)
    # Persist nothing (no legacy files and no PostgreSQL rows).
    assert not (config_dir / "settings.json").exists()
    assert not (config_dir / "secrets").exists()
    assert _db_values() == {}
    assert _db_secrets() == {}


async def test_test_s3_not_configured_without_secrets(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_builder(**kwargs: Any) -> Any:
        raise AssertionError("builder must not run without credentials")

    monkeypatch.setattr(setup_service, "build_s3_client", forbidden_builder)

    response = await client.post(
        "/setup/test-s3",
        json={**PAYLOAD, "s3_access_key": "", "s3_secret_key": ""},
        headers={"X-Setup-Token": _token()},
    )

    assert response.status_code == 200
    assert response.json() == {"ok": False, "error_code": "not_configured"}
    _assert_secret_free(response.text)


async def test_test_s3_blank_fields_fall_back_to_stored_db_secrets(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Legacy files with different values must be ignored; stored PostgreSQL
    # secrets are the only fallback.
    secrets_dir = config_dir / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "s3_access_key").write_text("legacy-file-access\n", encoding="utf-8")
    (secrets_dir / "s3_secret_key").write_text("legacy-file-secret\n", encoding="utf-8")
    _seed_setup_state(secrets={"s3_access_key": "stored-access", "s3_secret_key": "stored-secret"})
    captured: dict[str, Any] = {}

    def builder(**kwargs: Any) -> FakeS3Client:
        captured.update(kwargs)
        return FakeS3Client()

    monkeypatch.setattr(setup_service, "build_s3_client", builder)

    response = await client.post(
        "/setup/test-s3",
        json={**PAYLOAD, "s3_access_key": "", "s3_secret_key": ""},
        headers={"X-Setup-Token": _token()},
    )

    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    assert captured["access_key"] == "stored-access"
    assert captured["secret_key"] == "stored-secret"
    _assert_secret_free(response.text)


async def test_complete_writes_encrypted_secrets_settings_marker_and_invalidates_token(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)
    token = _token()

    response = await client.post(
        "/setup/complete",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["setup_complete"] is True
    assert body["s3_bucket"] == "media-bucket"
    assert body["access_key_present"] is True
    _assert_secret_free(response.text)

    # Completion invalidates the per-boot token for this process (and no
    # token/settings/secret files were created on the volume).
    assert not (config_dir / "setup.token").exists()
    assert not (config_dir / "settings.json").exists()
    assert not (config_dir / "secrets").exists()
    assert setup_service.setup_token_matches(token) is False
    assert setup_service.get_or_create_setup_token() is None

    values = _db_values()
    assert values["s3_bucket"] == "media-bucket"
    assert values["s3_endpoint_url"] == "https://s3.example.test:9000"
    assert values["s3_region"] == "us-east-1"
    assert values["s3_addressing_style"] == "path"
    assert "s3_access_key_file" not in values
    assert "s3_secret_key_file" not in values

    state = _db_state()
    assert state["setup_completed_at"] is not None
    secrets = _db_secrets()
    assert set(secrets) == {"s3_access_key", "s3_secret_key"}
    assert ACCESS_SENTINEL not in secrets["s3_access_key"]
    assert SECRET_SENTINEL not in secrets["s3_secret_key"]
    assert decrypt_secret(settings.settings_key, secrets["s3_access_key"]) == ACCESS_SENTINEL
    assert decrypt_secret(settings.settings_key, secrets["s3_secret_key"]) == SECRET_SENTINEL

    # Live pickup without restart: the next request/task refresh applies the
    # persisted config to the process view (the setup request itself reads an
    # injected snapshot and never mutates the singleton).
    from app.core.settings_sync import read_snapshot_sync, refresh_runtime_settings_sync

    refresh_runtime_settings_sync(settings)
    assert resolve_s3_config(settings).configured is True
    snapshot = read_snapshot_sync(settings)
    assert snapshot.setup_complete is True
    assert snapshot.values["s3_bucket"] == "media-bucket"


async def test_complete_probe_failure_persists_nothing(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_probe(monkeypatch, FakeS3Error("NoSuchBucket", 404))
    token = _token()

    response = await client.post(
        "/setup/complete",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "bucket_not_found"
    _assert_secret_free(response.text, caplog.text)
    assert not (config_dir / "settings.json").exists()
    assert not (config_dir / "secrets").exists()
    assert _db_values() == {}
    assert _db_secrets() == {}
    # Probe failure withholds the marker and keeps the token valid.
    assert setup_service.setup_token_matches(token) is True
    assert not (config_dir / "setup.token").exists()
    status = await client.get("/setup/status")
    assert status.json()["setup_complete"] is False


async def test_complete_force_skips_probe_save_anyway(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_builder(**kwargs: Any) -> Any:
        raise AssertionError("force must skip the live probe")

    monkeypatch.setattr(setup_service, "build_s3_client", forbidden_builder)

    response = await _complete(client, config_dir, force=True)

    assert response.status_code == 200, response.text
    assert response.json()["setup_complete"] is True
    _assert_secret_free(response.text)


async def test_complete_without_settings_key_fails_closed_coded(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "settings_key", SecretStr(""))
    _stub_probe(monkeypatch, None)
    token = _token()

    response = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "force": True},
        headers={"X-Setup-Token": token},
    )

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "settings_key_missing"
    _assert_secret_free(response.text)
    assert _db_values() == {}
    assert _db_secrets() == {}
    assert _db_state()["setup_completed_at"] is None
    assert setup_service.setup_token_matches(token) is True


@pytest.mark.parametrize(
    ("key_value", "expected_code"),
    [
        ("", "settings_key_missing"),
        ("test-wrong-settings-key-cccccccccccc", "settings_secret_unreadable"),
    ],
)
async def test_complete_unreadable_stored_secret_returns_coded_error(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    key_value: str,
    expected_code: str,
) -> None:
    from pydantic import SecretStr

    _seed_setup_state(secrets={"s3_access_key": "stored-access", "s3_secret_key": "stored-secret"})
    _stub_probe(monkeypatch, None)
    monkeypatch.setattr(settings, "settings_key", SecretStr(key_value))

    response = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "s3_access_key": "", "s3_secret_key": "", "force": True},
        headers={"X-Setup-Token": _token()},
    )

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == expected_code
    assert "access key is required" not in response.text
    _assert_secret_free(response.text)
    assert _db_state()["setup_completed_at"] is None


async def test_complete_blank_secret_keeps_stored_and_submitted_replaces(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_setup_state(secrets={"s3_access_key": "stored-access", "s3_secret_key": "stored-secret"})
    before = _db_secrets()
    _stub_probe(monkeypatch, None)

    response = await _complete(
        client,
        config_dir,
        s3_access_key="replacement-access",
        s3_secret_key="",
    )

    assert response.status_code == 200, response.text
    after = _db_secrets()
    assert decrypt_secret(settings.settings_key, after["s3_access_key"]) == "replacement-access"
    assert after["s3_access_key"] != before["s3_access_key"]
    # Blank kept the stored secret value (re-encrypted under the same key).
    assert decrypt_secret(settings.settings_key, after["s3_secret_key"]) == "stored-secret"
    assert "replacement-access" not in after["s3_access_key"]
    assert "stored-secret" not in after["s3_secret_key"]
    _assert_secret_free(response.text)


async def test_complete_blank_secret_without_stored_is_error(
    client: AsyncClient, config_dir: Path
) -> None:
    response = await _complete(client, config_dir, s3_access_key="", s3_secret_key="", force=True)

    assert response.status_code == 422, response.text
    fields = {item["field"]: item["detail"] for item in response.json()["errors"]}
    assert "s3_access_key" in fields
    assert "s3_secret_key" in fields
    assert not (config_dir / "settings.json").exists()
    assert _db_values() == {}
    assert _db_secrets() == {}


async def test_complete_validation_errors(client: AsyncClient, config_dir: Path) -> None:
    token = _token()

    bad_scheme = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "s3_endpoint_url": "ftp://s3.example.test"},
        headers={"X-Setup-Token": token},
    )
    empty_bucket = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "s3_bucket": "  "},
        headers={"X-Setup-Token": token},
    )
    bad_addressing = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "s3_addressing_style": "sideways"},
        headers={"X-Setup-Token": token},
    )

    for response in (bad_scheme, empty_bucket, bad_addressing):
        assert response.status_code == 422, response.text
    _assert_secret_free(bad_scheme.text, empty_bucket.text, bad_addressing.text)
    assert not (config_dir / "settings.json").exists()
    assert _db_values() == {}
    assert _db_secrets() == {}


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:urlpass123@s3.example.test:9000",
        "https://user@s3.example.test:9000",
        "https://s3.example.test:9000?region=eu",
        "https://s3.example.test:9000#frag",
    ],
)
async def test_complete_rejects_userinfo_query_fragment_endpoints(
    client: AsyncClient, config_dir: Path, endpoint: str
) -> None:
    token = _token()
    response = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "s3_endpoint_url": endpoint},
        headers={"X-Setup-Token": token},
    )

    assert response.status_code == 422, response.text
    assert "urlpass123" not in response.text
    _assert_secret_free(response.text)
    assert not (config_dir / "settings.json").exists()
    assert _db_values() == {}
    assert _db_secrets() == {}
    assert setup_service.setup_token_matches(token) is True
    assert not (config_dir / "setup.token").exists()


async def test_complete_normalizes_schemesless_endpoint_to_http(
    client: AsyncClient, config_dir: Path
) -> None:
    completed = await _complete(
        client,
        config_dir,
        force=True,
        s3_endpoint_url="truenas.example.test:9000",
    )

    assert completed.status_code == 200, completed.text
    assert completed.json()["s3_endpoint_url"] == "http://truenas.example.test:9000"
    assert _db_values()["s3_endpoint_url"] == "http://truenas.example.test:9000"
    _assert_secret_free(completed.text)


async def test_test_s3_rejects_unknown_keys(client: AsyncClient) -> None:
    # ``force`` belongs to complete only; unknown keys are rejected (422)
    # instead of being silently dropped.
    response = await client.post("/setup/test-s3", json={**PAYLOAD, "force": True})

    assert response.status_code == 422, response.text
    _assert_secret_free(response.text)


def test_missing_host_is_rejected_over_http_and_websocket(
    config_dir: Path,
) -> None:
    # An empty Host on the wire is a missing Host fail-closed, at transport
    # level (the hand-rolled ASGI scope test this replaces only re-asserted it).
    sync_client = TestClient(app, raise_server_exceptions=False)

    response = sync_client.get("/health", headers={"Host": ""})
    assert response.status_code == 400
    assert response.json()["code"] == "InvalidHost"

    with (
        pytest.raises(WebSocketDisconnect) as caught,
        sync_client.websocket_connect("/ws/jobs", headers={"Host": ""}) as socket,
    ):
        socket.receive_json()
    assert caught.value.code == 1008


def test_concurrent_completes_keep_bucket_and_secrets_consistent(
    config_dir: Path,
) -> None:
    token = _token()
    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    def complete(bucket: str, secret: str) -> None:
        try:
            barrier.wait(timeout=10)
            setup_service.complete_setup(
                Settings(config_dir=config_dir),
                endpoint_url="https://s3.example.test:9000",
                bucket=bucket,
                region="us-east-1",
                addressing_style="path",
                access_key=f"access-for-{bucket}",
                secret_key=secret,
                force=True,
            )
        except BaseException as exc:  # noqa: BLE001 - asserted in main thread
            errors.append(exc)

    threads = [
        threading.Thread(target=complete, args=("bucket-a", "secret-a-value")),
        threading.Thread(target=complete, args=("bucket-b", "secret-b-value")),
    ]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=30)

    assert errors == [], errors
    document = _db_values()
    secrets = _db_secrets()
    written_secret = decrypt_secret(settings.settings_key, secrets["s3_secret_key"])
    written_access = decrypt_secret(settings.settings_key, secrets["s3_access_key"])
    pairs = {
        "bucket-a": ("access-for-bucket-a", "secret-a-value"),
        "bucket-b": ("access-for-bucket-b", "secret-b-value"),
    }
    # The persisted endpoint/bucket and the secret rows are one completer's
    # pair, never an interleaved mismatch.
    assert pairs[document["s3_bucket"]] == (written_access, written_secret)
    assert not (config_dir / "setup.token").exists()
    assert setup_service.setup_token_matches(token) is False


async def test_post_complete_setup_routes_return_404(client: AsyncClient, config_dir: Path) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text

    status = await client.get("/setup/status")
    test_s3 = await client.post("/setup/test-s3", json=PAYLOAD)
    complete = await client.post("/setup/complete", json=PAYLOAD)
    for response in (status, test_s3, complete):
        assert response.status_code == 404, response.text
    _assert_secret_free(status.text, test_s3.text, complete.text)


async def test_settings_s3_facts_after_completion(client: AsyncClient, config_dir: Path) -> None:
    await _complete(client, config_dir, force=True)

    response = await client.get("/api/settings/s3")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["setup_complete"] is True
    assert body["s3_endpoint_url"] == "https://s3.example.test:9000"
    assert body["s3_bucket"] == "media-bucket"
    assert body["access_key_present"] is True
    assert body["secret_key_present"] is True
    _assert_secret_free(response.text)


async def test_pre_setup_gating_allowlist(client: AsyncClient, config_dir: Path) -> None:
    gated = await client.get("/api/shows")
    assert gated.status_code == 503, gated.text
    assert gated.json()["code"] == "setup_required"

    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    readyz = await client.get("/readyz")
    assert readyz.status_code == 503
    assert readyz.headers["cache-control"] == "no-store"
    assert readyz.json() == {
        "status": "degraded",
        "checks": {"setup": "not_configured"},
        "setup_complete": False,
    }

    # /ready was removed (only /readyz remains); it is not allowlisted
    # pre-setup, so the gate answers before routing.
    ready = await client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["code"] == "setup_required"

    # UI serving passes the gate (200 JSON root here because no built SPA
    # is present under app/ui in tests; 307 to /ui/ when it is).
    root = await client.get("/")
    assert root.status_code in {200, 307}
    ui = await client.get("/ui/")
    assert ui.status_code != 503


async def test_readyz_ok_after_completion(
    client: AsyncClient,
    config_dir: Path,
) -> None:
    async def ok() -> health_module.DependencyState:
        return "ok"

    app.dependency_overrides[get_health_probes] = lambda: HealthProbes(database=ok, valkey=ok)
    try:
        await _complete(client, config_dir, force=True)

        readyz = await client.get("/readyz")
    finally:
        app.dependency_overrides.pop(get_health_probes, None)
    assert readyz.status_code == 200
    assert readyz.headers["cache-control"] == "no-store"
    assert readyz.json() == {
        "status": "ok",
        "checks": {"database": "ok", "valkey": "ok"},
    }


async def test_readyz_complete_but_blank_s3_endpoint_is_503_secret_free(
    client: AsyncClient,
    config_dir: Path,
) -> None:
    async def must_not_probe() -> health_module.DependencyState:
        raise AssertionError("/readyz must not probe dependencies when S3 is unconfigured")

    app.dependency_overrides[get_health_probes] = lambda: HealthProbes(
        database=must_not_probe, valkey=must_not_probe
    )
    try:
        await _complete(client, config_dir, force=True)

        # Marker-present-but-blank-endpoint: setup reads complete, but the live
        # S3 config is not configured, so readiness must not report ready.
        _set_setting_value("s3_endpoint_url", "")

        response = await client.get("/readyz")
    finally:
        app.dependency_overrides.pop(get_health_probes, None)

    assert response.status_code == 503, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "status": "degraded",
        "checks": {"setup": "ok", "s3": "not_configured"},
        "setup_complete": True,
        "s3_configured": False,
        "reason": "s3_not_configured",
    }
    _assert_secret_free(response.text)


async def test_trusted_host_rejects_rebinding_style_host_post_setup(
    client: AsyncClient, config_dir: Path
) -> None:
    await _complete(client, config_dir, force=True)

    rebinding = await client.get("/health", headers={"Host": "evil.example.com"})
    assert rebinding.status_code == 400
    _assert_secret_free(rebinding.text)

    # An operator-pinned trusted host is admitted.
    _set_setting_value("trusted_hosts", ["nas.local"])
    reset_runtime_settings_state()
    # /health never touches the store: one gated request primes the
    # in-memory runtime view it validates Host against.
    primed = await client.get("/api/auth/session", headers={"Host": "nas.local"})
    assert primed.status_code == 200, primed.text
    admitted = await client.get("/health", headers={"Host": "nas.local"})
    assert admitted.status_code == 200

    loopback = await client.get("/health", headers={"Host": "127.0.0.1:8000"})
    assert loopback.status_code == 200


def test_websocket_rejected_pre_setup(
    config_dir: Path,
) -> None:
    sync_client = TestClient(app, raise_server_exceptions=False)

    with (
        pytest.raises(WebSocketDisconnect) as caught,
        sync_client.websocket_connect("/ws/jobs") as socket,
    ):
        socket.receive_json()

    assert caught.value.code == 1013


# --------------------------------------------------------------- model download


async def test_complete_blocked_when_model_download_fails_then_retry_completes(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_probe(monkeypatch, None)

    async def fail(_config: object = None) -> None:
        raise ModelDownloadError("download_failed", "YuNet face detector: download failed")

    monkeypatch.setattr(setup_service, "_run_model_download", fail)
    token = _token()

    for extra in ({}, {"force": True}):
        # Force only skips the S3 probe: completion stays blocked.
        response = await client.post(
            "/setup/complete",
            json={**PAYLOAD, **extra},
            headers={"X-Setup-Token": token},
        )
        assert response.status_code == 422, response.text
        assert response.json()["code"] == "download_failed"
        _assert_secret_free(response.text)
        # Marker withheld (settings persisted without it), token intact.
        assert setup_service.setup_token_matches(token) is True
        assert not (config_dir / "setup.token").exists()
        assert settings.setup_complete is False
        assert _db_state()["setup_completed_at"] is None
        assert _db_values()["s3_bucket"] == "media-bucket"
        assert _db_secrets()

    status = await client.get("/setup/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["models_state"] == "failed"
    assert body["models_error_code"] == "download_failed"
    assert body["models_total"] == len(ARTIFACTS)
    assert body["setup_complete"] is False
    _assert_secret_free(status.text)

    async def ok(_config: object = None) -> None:
        return None

    monkeypatch.setattr(setup_service, "_run_model_download", ok)
    retry = await client.post(
        "/setup/complete",
        json=PAYLOAD,
        headers={"X-Setup-Token": token},
    )
    assert retry.status_code == 200, retry.text
    assert retry.json()["setup_complete"] is True
    assert retry.json()["models_state"] == "complete"
    assert not (config_dir / "setup.token").exists()
    assert setup_service.setup_token_matches(token) is False
    _assert_secret_free(retry.text)


async def test_complete_retry_uses_corrected_s3_values_for_download_and_status(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed download's persisted values never pin the retry's config."""

    seen: list[Any] = []

    async def flaky(_config: Any = None) -> None:
        seen.append(_config)
        if len(seen) == 1:
            raise ModelDownloadError("download_failed", "download failed")

    monkeypatch.setattr(setup_service, "_run_model_download", flaky)
    token = _token()

    first = await client.post(
        "/setup/complete",
        json={**PAYLOAD, "force": True},
        headers={"X-Setup-Token": token},
    )
    assert first.status_code == 422, first.text
    assert first.json()["code"] == "download_failed"
    # The failed attempt persisted its values without the marker.
    assert _db_values()["s3_bucket"] == "media-bucket"

    corrected = {
        **PAYLOAD,
        "s3_bucket": "corrected-bucket",
        "s3_endpoint_url": "https://corrected.example.test:9000",
        "force": True,
    }
    retry = await client.post(
        "/setup/complete",
        json=corrected,
        headers={"X-Setup-Token": token},
    )

    assert retry.status_code == 200, retry.text
    assert retry.json()["setup_complete"] is True
    assert retry.json()["s3_bucket"] == "corrected-bucket"
    assert retry.json()["s3_endpoint_url"] == "https://corrected.example.test:9000"
    # The download runs after the write, against the just-corrected config.
    assert len(seen) == 2
    assert seen[-1].s3_bucket == "corrected-bucket"
    assert seen[-1].s3_endpoint_url == "https://corrected.example.test:9000"
    _assert_secret_free(retry.text)


async def test_status_models_fields_present_pre_and_post_setup(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre = await client.get("/setup/status")
    assert pre.status_code == 200, pre.text
    pre_body = pre.json()
    assert pre_body["models_state"] == "not_started"
    assert pre_body["models_total"] == 0
    assert pre_body["models_done"] == 0
    assert pre_body["models_current"] is None
    assert pre_body["models_error_code"] is None
    _assert_secret_free(pre.text)

    _stub_probe(monkeypatch, None)
    completed = await _complete(client, config_dir)
    assert completed.status_code == 200, completed.text
    assert completed.json()["models_state"] == "complete"
    assert completed.json()["models_total"] == len(ARTIFACTS)
    assert completed.json()["models_done"] == len(ARTIFACTS)

    post = await client.get("/api/settings/s3")
    assert post.status_code == 200, post.text
    post_body = post.json()
    assert post_body["models_state"] == "complete"
    assert post_body["models_total"] == len(ARTIFACTS)
    assert post_body["models_done"] == len(ARTIFACTS)
    assert post_body["models_current"] is None
    assert post_body["models_error_code"] is None
    _assert_secret_free(post.text)


async def test_download_models_endpoint_happy_and_idempotent_complete(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text

    calls: list[int] = []

    async def ok(_config: object = None) -> None:
        calls.append(1)

    monkeypatch.setattr(setup_service, "_run_model_download", ok)
    # Simulate a fresh process whose in-memory state has not run yet.
    setup_service.reset_model_download_state()

    first = await client.post("/api/settings/download-models")
    assert first.status_code == 200, first.text
    assert first.json()["models_state"] == "complete"
    assert first.json()["setup_complete"] is True
    assert len(calls) == 1
    _assert_secret_free(first.text)

    second = await client.post("/api/settings/download-models")
    assert second.status_code == 200, second.text
    assert second.json()["models_state"] == "complete"
    assert len(calls) == 1  # idempotent: no second run
    _assert_secret_free(second.text)


async def test_download_models_endpoint_failure_sets_failed_state(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text

    async def fail(_config: object = None) -> None:
        raise ModelDownloadError("upload_failed", "upload failed (object storage)")

    monkeypatch.setattr(setup_service, "_run_model_download", fail)
    setup_service.reset_model_download_state()

    response = await client.post("/api/settings/download-models")
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "upload_failed"
    _assert_secret_free(response.text)

    status = await client.get("/api/settings/s3")
    assert status.json()["models_state"] == "failed"
    assert status.json()["models_error_code"] == "upload_failed"
    _assert_secret_free(status.text)


async def test_download_models_endpoint_already_running_is_422(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(_config: object = None) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(setup_service, "_run_model_download", slow)
    setup_service.reset_model_download_state()

    first_task = asyncio.create_task(client.post("/api/settings/download-models"))
    await asyncio.wait_for(started.wait(), timeout=5)

    during = await client.get("/api/settings/s3")
    assert during.json()["models_state"] == "downloading"

    second = await client.post("/api/settings/download-models")
    assert second.status_code == 422, second.text
    _assert_secret_free(second.text)

    release.set()
    first = await first_task
    assert first.status_code == 200, first.text
    assert first.json()["models_state"] == "complete"
    _assert_secret_free(first.text)


# ------------------------------------------- bucket-derived model status

_MODEL_KEYS = [f"models/{a.relative_path.as_posix()}" for a in ARTIFACTS]

OPERATOR_FIELDS = {
    "asr_backend",
    "asr_language",
    "diarizer_backend",
    "face_backend",
    "face_embed_backend",
    "voice_backend",
    "asd_backend",
    "include_asd",
    "vad_backend",
    "voice_floor",
    "voice_margin",
    "face_floor",
    "face_margin",
    "voice_asnorm",
    "voice_qmf_k",
    "asd_aggregation",
    "asd_smoothing_frames",
    "asd_competition",
    "asd_tracked_crops",
    "voice_window_s",
    "voice_min_window_s",
    "voice_max_windows",
    "upload_max_bytes",
    "upload_max_files",
    "queue_names",
    "models_dir",
}


class FakeModelStore:
    """Fake bucket for the model-status probe: HEADs only, no network."""

    def __init__(self, present: set[str], *, fail: bool = False) -> None:
        self.present = present
        self.fail = fail
        self.head_calls: list[str] = []

    async def head(self, key: str) -> ObjectHead | None:
        self.head_calls.append(key)
        if self.fail:
            raise RuntimeError(f"probe exploded {SECRET_SENTINEL}")
        if key in self.present:
            return ObjectHead(key=key, size_bytes=1)
        return None


async def test_bucket_probe_head_failure_falls_back_to_not_started(
    tmp_path: Path,
) -> None:
    config = Settings(config_dir=tmp_path)
    fake = FakeModelStore(set(_MODEL_KEYS), fail=True)

    status = await setup_service.build_status_async(config, model_store=fake)

    assert status["models_state"] == "not_started"
    assert status["models_done"] == 0
    assert status["models_total"] == 0
    _assert_secret_free(str(status))


async def test_bucket_probe_in_memory_states_keep_precedence(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each live in-memory state, driven via the download endpoint, wins
    over a fully populated bucket: the probe must not even run."""
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text
    fake = FakeModelStore(set(_MODEL_KEYS))
    monkeypatch.setattr(setup_service, "models_store", lambda _config: fake)

    # downloading: a slow stub holds the run single-flight while we read.
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(_config: object = None) -> None:
        started.set()
        await release.wait()

    setup_service.reset_model_download_state()
    monkeypatch.setattr(setup_service, "_run_model_download", slow)
    task = asyncio.create_task(client.post("/api/settings/download-models"))
    await asyncio.wait_for(started.wait(), timeout=5)
    body = (await client.get("/api/settings/s3")).json()
    assert body["models_state"] == "downloading"
    assert fake.head_calls == []
    release.set()
    assert (await task).status_code == 200

    # failed: the download endpoint records the failure state.
    async def fail(_config: object = None) -> None:
        raise ModelDownloadError("download_failed", "download failed")

    setup_service.reset_model_download_state()
    monkeypatch.setattr(setup_service, "_run_model_download", fail)
    failed_response = await client.post("/api/settings/download-models")
    assert failed_response.status_code == 422, failed_response.text
    body = (await client.get("/api/settings/s3")).json()
    assert body["models_state"] == "failed"
    assert body["models_error_code"] == "download_failed"
    assert fake.head_calls == []

    # complete: a successful run leaves the endpoint reporting complete.
    async def ok(_config: object = None) -> None:
        return None

    setup_service.reset_model_download_state()
    monkeypatch.setattr(setup_service, "_run_model_download", ok)
    done_response = await client.post("/api/settings/download-models")
    assert done_response.status_code == 200, done_response.text
    body = (await client.get("/api/settings/s3")).json()
    assert body["models_state"] == "complete"
    assert body["models_total"] == len(ARTIFACTS)
    assert body["models_done"] == len(ARTIFACTS)
    assert fake.head_calls == []


@pytest.mark.parametrize(
    ("present_count", "expected_state"),
    [(len(ARTIFACTS), "complete"), (3, "partial"), (0, "not_started")],
)
async def test_s3_settings_derives_model_status_from_bucket(
    client: AsyncClient,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    present_count: int,
    expected_state: str,
) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text

    # Simulate a fresh API process: in-memory state reset, bucket populated.
    setup_service.reset_model_download_state()
    fake = FakeModelStore(set(_MODEL_KEYS[:present_count]))
    monkeypatch.setattr(setup_service, "models_store", lambda _config: fake)

    response = await client.get("/api/settings/s3")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["models_state"] == expected_state
    if present_count:
        assert body["models_done"] == present_count
        assert body["models_total"] == len(ARTIFACTS)
    else:
        assert body["models_done"] == 0
        assert body["models_total"] == 0
    assert fake.head_calls == _MODEL_KEYS
    _assert_secret_free(response.text)


async def test_s3_settings_store_failure_falls_back_secret_free(
    client: AsyncClient, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = await _complete(client, config_dir, force=True)
    assert completed.status_code == 200, completed.text
    setup_service.reset_model_download_state()

    def broken_factory(_config: Any) -> Any:
        raise RuntimeError(f"factory exploded {SECRET_SENTINEL}")

    monkeypatch.setattr(setup_service, "models_store", broken_factory)

    response = await client.get("/api/settings/s3")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["models_state"] == "not_started"
    assert body["models_done"] == 0
    assert body["models_total"] == 0
    _assert_secret_free(response.text)


# --------------------------------------------------------- operator facts


async def test_operator_endpoint_shape_and_no_secrets(
    client: AsyncClient,
    config_dir: Path,
) -> None:
    await _complete(client, config_dir, force=True)
    # Persist through the store: the request reads its own RuntimeSettings
    # snapshot, so a live-singleton patch is invisible by design.
    _set_setting_value("match_floor", 0.71)
    _set_setting_value("match_margin", 0.09)
    _set_setting_value("face_match_floor", None)
    _set_setting_value("face_match_margin", None)
    _set_setting_value("asr_language", None)
    # Representative effective values (one per field group) so the settings →
    # operator-facts mapping stays pinned without echoing every field.
    _set_setting_value("queue_names", "cpu,gpu:0")
    _set_setting_value("models_dir", str(config_dir / "models"))
    _set_setting_value("upload_max_bytes", 12345)
    _set_setting_value("upload_max_files", 7)
    _set_setting_value("asr_backend", "sherpa")
    _set_setting_value("voice_backend", "test-voice-backend")
    _set_setting_value("face_backend", "test-face-backend")
    reset_runtime_settings_state()

    response = await client.get("/api/settings/operator")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == OPERATOR_FIELDS
    assert body["asr_language"] is None  # null = auto
    assert body["voice_floor"] == pytest.approx(0.71)
    assert body["voice_margin"] == pytest.approx(0.09)
    # Unset face settings inherit the legacy gates (settings layer only).
    assert body["face_floor"] == pytest.approx(0.71)
    assert body["face_margin"] == pytest.approx(0.09)
    assert body["queue_names"] == "cpu,gpu:0"
    assert body["models_dir"] == str(config_dir / "models")
    assert body["upload_max_bytes"] == 12345
    assert body["upload_max_files"] == 7
    assert body["asr_backend"] == "sherpa"
    assert body["voice_backend"] == "test-voice-backend"
    assert body["face_backend"] == "test-face-backend"
    # No secret material or secret-file plumbing anywhere in the payload.
    assert not any("secret" in key or "access_key" in key for key in body)
    _assert_secret_free(response.text)


async def test_operator_endpoint_face_specific_overrides_legacy(
    client: AsyncClient,
    config_dir: Path,
) -> None:
    await _complete(client, config_dir, force=True)
    _set_setting_value("match_floor", 0.71)
    _set_setting_value("match_margin", 0.09)
    _set_setting_value("face_match_floor", 0.81)
    _set_setting_value("face_match_margin", 0.12)
    reset_runtime_settings_state()

    response = await client.get("/api/settings/operator")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["voice_floor"] == pytest.approx(0.71)
    assert body["voice_margin"] == pytest.approx(0.09)
    assert body["face_floor"] == pytest.approx(0.81)
    assert body["face_margin"] == pytest.approx(0.12)
    _assert_secret_free(response.text)


async def test_operator_endpoint_gated_pre_setup(client: AsyncClient, config_dir: Path) -> None:
    response = await client.get("/api/settings/operator")

    assert response.status_code == 503, response.text
    _assert_secret_free(response.text)
