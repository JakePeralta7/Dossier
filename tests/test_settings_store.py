"""PostgreSQL settings/secrets/setup store: validation, encryption, legacy import, live OIDC."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import text

from app.config import Settings, settings
from app.core.settings_crypto import encrypt_secret
from app.core.settings_errors import (
    SettingsConflictError,
    SettingsKeyMissingError,
    SettingsValidationError,
)
from app.core.settings_sync import read_snapshot_sync
from app.repositories.unit_of_work import UnitOfWork
from app.services.settings_store import SettingsStoreService
from tests.conftest import TEST_SETTINGS_KEY


def _cfg(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "config_dir": tmp_path,
        "settings_key": TEST_SETTINGS_KEY,
    }
    values.update(overrides)
    return Settings(**values)


async def _reset_store(uow: UnitOfWork, *, complete: bool = False) -> None:
    await uow.session.execute(text("DELETE FROM settings_values"))
    await uow.session.execute(text("DELETE FROM settings_secrets"))
    await uow.session.execute(
        text(
            "UPDATE settings_state SET setup_completed_at = :marker, "
            "legacy_imported_at = NULL, revision = revision + 1 WHERE id = 1"
        ),
        {"marker": datetime(2026, 1, 1, tzinfo=UTC) if complete else None},
    )
    await uow.session.flush()


async def test_update_settings_validates_encrypts_and_bumps_revision(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    await _reset_store(uow)
    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    before = await service.current_snapshot(cfg, force=True)

    snapshot = await service.update_settings(
        values={
            "match_floor": 0.71,
            "include_asd": False,
            "oidc_allowed_groups": [" admins ", "", "reviewers"],
        },
        secrets={
            "s3_access_key": "AKID-SENTINEL",
            "oidc_client_secret": "OIDC-SECRET-SENTINEL",
        },
        actor="tester",
    )

    assert snapshot.revision == before.revision + 1
    assert snapshot.values["match_floor"] == pytest.approx(0.71)
    assert snapshot.values["include_asd"] is False
    assert snapshot.values["oidc_allowed_groups"] == ["admins", "reviewers"]
    assert snapshot.secrets["s3_access_key"] == "AKID-SENTINEL"
    assert snapshot.secrets["oidc_client_secret"] == "OIDC-SECRET-SENTINEL"
    assert cfg.match_floor == pytest.approx(0.71)
    assert cfg.include_asd is False

    rows = (await uow.session.execute(text("SELECT key, ciphertext FROM settings_secrets"))).all()
    ciphertexts = {str(row[0]): str(row[1]) for row in rows}
    assert set(ciphertexts) == {"s3_access_key", "oidc_client_secret"}
    assert "AKID-SENTINEL" not in ciphertexts["s3_access_key"]
    assert "OIDC-SECRET-SENTINEL" not in ciphertexts["oidc_client_secret"]

    # Secret semantics: blank keeps, explicit None clears, non-empty replaces.
    kept = await service.update_settings(
        secrets={"s3_access_key": "  ", "oidc_client_secret": None}
    )
    assert kept.secrets["s3_access_key"] == "AKID-SENTINEL"
    assert "oidc_client_secret" not in kept.secrets
    assert "oidc_client_secret" not in kept.secret_keys

    with pytest.raises(SettingsConflictError):
        await service.update_settings(
            values={"match_floor": 0.5}, expected_revision=before.revision
        )
    with pytest.raises(SettingsValidationError) as invalid:
        await service.update_settings(values={"match_floor": 9.0})
    assert "match_floor" in invalid.value.fields
    assert "9.0" not in str(invalid.value)
    with pytest.raises(SettingsValidationError):
        await service.update_settings(values={"database_url": "postgresql://evil"})
    with pytest.raises(SettingsValidationError):
        await service.update_settings(secrets={"unexpected_secret": "x"})

    completed = await service.set_setup_completed(datetime(2026, 12, 16, tzinfo=UTC), actor="setup")
    assert completed.setup_complete is True
    assert cfg.setup_complete is True
    assert completed.revision == kept.revision + 1


async def test_missing_settings_key_fails_secret_writes_and_reads_closed(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    await _reset_store(uow)
    cfg = _cfg(tmp_path, settings_key="")
    service = SettingsStoreService(uow, config=cfg)

    # Non-secret settings remain readable/writable without the key.
    snapshot = await service.update_settings(values={"match_floor": 0.7})
    assert snapshot.values["match_floor"] == pytest.approx(0.7)
    assert snapshot.secrets == {}

    with pytest.raises(SettingsKeyMissingError) as caught:
        await service.update_settings(secrets={"s3_access_key": "AKID"})
    assert caught.value.code == "settings_key_missing"
    assert "AKID" not in str(caught.value)

    # Seed a valid ciphertext directly, then read with missing and wrong keys.
    ciphertext = encrypt_secret(TEST_SETTINGS_KEY, "STORED-SECRET-SENTINEL")
    await uow.session.execute(
        text(
            "INSERT INTO settings_secrets (key, ciphertext) VALUES "
            "('oidc_client_secret', :ciphertext)"
        ),
        {"ciphertext": ciphertext},
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()

    missing = await service.current_snapshot(cfg, force=True)
    assert missing.secret_errors["oidc_client_secret"] == "settings_key_missing"
    assert "oidc_client_secret" in missing.secret_keys
    assert "oidc_client_secret" not in missing.secrets
    assert "STORED-SECRET-SENTINEL" not in repr(missing)

    wrong_cfg = _cfg(
        tmp_path,
        settings_key="test-wrong-settings-key-cccccccccccc",
    )
    wrong_service = SettingsStoreService(uow, config=wrong_cfg)
    wrong = await wrong_service.current_snapshot(wrong_cfg, force=True)
    assert wrong.secret_errors["oidc_client_secret"] == "settings_secret_unreadable"
    assert "STORED-SECRET-SENTINEL" not in repr(wrong)
    assert ciphertext not in repr(wrong)


async def test_legacy_import_is_atomic_once_names_only_and_never_overrides(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _reset_store(uow)
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    access = secrets_dir / "s3_access_key"
    secret = secrets_dir / "s3_secret_key"
    oidc_secret = secrets_dir / "oidc_client_secret"
    access.write_text("LEGACY-ACCESS-SENTINEL\n", encoding="utf-8")
    secret.write_text("LEGACY-SECRET-SENTINEL\n", encoding="utf-8")
    oidc_secret.write_text("LEGACY-OIDC-SENTINEL\n", encoding="utf-8")
    legacy_path = tmp_path / "settings.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "setup_completed_at": "2026-12-10T00:00:00Z",
                "s3_endpoint_url": "https://legacy.example.test:9000",
                "s3_bucket": "legacy-bucket",
                "s3_region": "eu-legacy-1",
                "s3_addressing_style": "virtual",
                "database_url": "postgresql://evil",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_INCLUDE_ASD", "false")
    monkeypatch.setenv("DOSSIER_MATCH_FLOOR", "0.73")
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_SECRET", "LEGACY-OIDC-ENV-SENTINEL")

    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    settings_logger = logging.getLogger("dossier.settings")
    was_disabled = settings_logger.disabled
    settings_logger.disabled = False
    try:
        result = await service.import_legacy_if_needed(cfg, apply_after=True)
    finally:
        settings_logger.disabled = was_disabled

    assert not result.already_imported
    assert set(result.imported_settings) >= {
        "s3_endpoint_url",
        "s3_bucket",
        "s3_region",
        "s3_addressing_style",
        "include_asd",
        "match_floor",
    }
    assert set(result.imported_secrets) == {
        "s3_access_key",
        "s3_secret_key",
        "oidc_client_secret",
    }
    assert result.imported_setup_complete is True
    assert cfg.setup_complete is True
    assert cfg.s3_bucket == "legacy-bucket"
    assert cfg.include_asd is False
    assert cfg.match_floor == pytest.approx(0.73)
    assert cfg.s3_access_key.get_secret_value() == "LEGACY-ACCESS-SENTINEL"
    assert cfg.s3_secret_key.get_secret_value() == "LEGACY-SECRET-SENTINEL"
    assert cfg.oidc_client_secret.get_secret_value() == "LEGACY-OIDC-ENV-SENTINEL"

    # Legacy files stay untouched as an archive.
    assert access.read_text(encoding="utf-8") == "LEGACY-ACCESS-SENTINEL\n"
    assert legacy_path.exists()

    # Secrets are encrypted at rest; warnings name settings but carry no values.
    rows = (await uow.session.execute(text("SELECT ciphertext FROM settings_secrets"))).all()
    for row in rows:
        blob = str(row[0])
        for sentinel in (
            "LEGACY-ACCESS-SENTINEL",
            "LEGACY-SECRET-SENTINEL",
            "LEGACY-OIDC-ENV-SENTINEL",
        ):
            assert sentinel not in blob
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert "s3_bucket" in log_text
    for sentinel in (
        "LEGACY-ACCESS-SENTINEL",
        "LEGACY-SECRET-SENTINEL",
        "LEGACY-OIDC-ENV-SENTINEL",
        "legacy-bucket",
        "0.73",
    ):
        assert sentinel not in log_text

    # Second call is a no-op and never overrides persisted values.
    legacy_path.write_text(
        json.dumps({"schema_version": 1, "s3_bucket": "changed-bucket"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "changed-env-bucket")
    again = await service.import_legacy_if_needed(cfg, apply_after=False)
    assert again.already_imported
    snapshot = await service.current_snapshot(cfg, force=True)
    assert snapshot.values["s3_bucket"] == "legacy-bucket"


async def test_legacy_import_covers_expanded_ui_fields_and_paths(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _reset_store(uow)
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trusted_hosts": ["file.example.test"],
                "datasets_dir": "/data/legacy-datasets",
                "face_model_path": "/models/legacy-face.onnx",
                "queue_names": "cpu",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_TRUSTED_HOSTS", "env.example.test,env2.example.test")
    monkeypatch.setenv("DOSSIER_JOB_CANCEL_TIMEOUT_S", "1.5")
    monkeypatch.setenv("DOSSIER_JOBS_WS_POLL_S", "0.5")
    monkeypatch.setenv("DOSSIER_JOBS_WS_LIMIT", "25")
    monkeypatch.setenv("DOSSIER_LOCK_TTL_MS", "250000")
    monkeypatch.setenv("DOSSIER_LOCK_HEARTBEAT_S", "50")
    monkeypatch.setenv("DOSSIER_FILMCRAFT_CLI_PATH", "/opt/legacy-cli")
    monkeypatch.setenv("DOSSIER_FILMCRAFT_EXPECTED_VERSION", "9.9.9")
    monkeypatch.setenv("DOSSIER_VOICE_ASNORM", "true")
    monkeypatch.setenv("DOSSIER_VOICE_QMF_K", "0.2")
    monkeypatch.setenv("DOSSIER_VAD_ENERGY_FIXED_DB", "-40")
    monkeypatch.setenv("DOSSIER_ASR_LANGUAGE", "he")
    monkeypatch.setenv("DOSSIER_UPLOAD_DIR", "/data/legacy-uploads")
    monkeypatch.setenv("DOSSIER_EXPORT_MAX_BYTES", "0")  # invalid bound

    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    result = await service.import_legacy_if_needed(cfg, apply_after=True)

    assert cfg.trusted_hosts == ["env.example.test", "env2.example.test"]
    assert cfg.queue_name == "cpu"
    assert cfg.queue_names == "cpu"
    assert cfg.worker_max_jobs == 4
    assert cfg.job_cancel_timeout_s == pytest.approx(1.5)
    assert cfg.jobs_ws_poll_s == pytest.approx(0.5)
    assert cfg.jobs_ws_limit == 25
    assert cfg.lock_ttl_ms == 250_000
    assert cfg.lock_heartbeat_s == pytest.approx(50.0)
    assert cfg.filmcraft_cli_path == Path("/opt/legacy-cli")
    assert cfg.filmcraft_expected_version == "9.9.9"
    assert cfg.voice_asnorm is True
    assert cfg.voice_qmf_k == pytest.approx(0.2)
    assert cfg.vad_energy_fixed_db == pytest.approx(-40.0)
    assert cfg.asr_language == "he"
    assert cfg.datasets_dir == Path("/data/legacy-datasets")
    assert cfg.face_model_path == Path("/models/legacy-face.onnx")
    assert cfg.upload_dir == Path("/data/legacy-uploads")
    assert "export_max_bytes" not in result.imported_settings
    assert any("export_max_bytes" in problem for problem in result.problems)
    assert all(problem.strip() != "0" for problem in result.problems)
    assert cfg.export_max_bytes == 32 * 1024**3

    # Path fields are stored as JSON strings in PostgreSQL.
    rows = (
        await uow.session.execute(
            text(
                "SELECT key, value FROM settings_values "
                "WHERE key IN ('datasets_dir', 'face_model_path', 'upload_dir', 'trusted_hosts')"
            )
        )
    ).all()
    stored = {str(row[0]): row[1] for row in rows}
    assert stored["datasets_dir"] == str(Path("/data/legacy-datasets"))
    assert stored["face_model_path"] == str(Path("/models/legacy-face.onnx"))
    assert stored["upload_dir"] == str(Path("/data/legacy-uploads"))
    assert stored["trusted_hosts"] == ["env.example.test", "env2.example.test"]
    all_keys = (await uow.session.execute(text("SELECT key FROM settings_values"))).scalars().all()
    assert "queue_name" not in all_keys
    assert "worker_max_jobs" not in all_keys


async def test_legacy_import_skips_existing_db_values_and_defers_without_key(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _reset_store(uow)
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-10T00:00:00Z",
                "s3_bucket": "legacy-bucket",
            }
        ),
        encoding="utf-8",
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "s3_access_key").write_text("LEGACY-AKID\n", encoding="utf-8")

    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    await service.update_settings(values={"s3_bucket": "db-bucket"}, actor="test")

    result = await service.import_legacy_if_needed(cfg, apply_after=False)
    assert "s3_bucket" in result.skipped_existing
    snapshot = await service.current_snapshot(cfg, force=True)
    assert snapshot.values["s3_bucket"] == "db-bucket"
    assert snapshot.secrets["s3_access_key"] == "LEGACY-AKID"
    assert snapshot.setup_complete is True

    # Missing settings key defers the whole import atomically (no partial
    # rows, marker stays unset so a later boot with the key can retry).
    await _reset_store(uow)
    keyless_cfg = _cfg(tmp_path, settings_key="")
    keyless = SettingsStoreService(uow, config=keyless_cfg)
    deferred = await keyless.import_legacy_if_needed(keyless_cfg, apply_after=False)
    assert deferred.deferred_key_missing is True
    assert deferred.deferred_secrets == ("s3_access_key",)
    snapshot = await keyless.current_snapshot(keyless_cfg, force=True)
    assert snapshot.values == {}
    assert snapshot.secrets == {}
    assert snapshot.legacy_imported_at is None
    assert snapshot.setup_completed_at is None

    # Malformed legacy file is warning-only (problem names the file, no values).
    await _reset_store(uow)
    (tmp_path / "settings.json").write_text(
        '{"schema_version": 1, "s3_bucket": "LEAK-SENTINEL", ', encoding="utf-8"
    )
    (secrets_dir / "s3_access_key").unlink()
    clean_cfg = _cfg(tmp_path)
    monkeypatch.delenv("DOSSIER_S3_ACCESS_KEY", raising=False)
    monkeypatch.delenv("DOSSIER_S3_ACCESS_KEY_ID", raising=False)
    malformed = await SettingsStoreService(uow, config=clean_cfg).import_legacy_if_needed(
        clean_cfg, apply_after=False
    )
    assert malformed.problems
    assert all("LEAK-SENTINEL" not in problem for problem in malformed.problems)


async def test_oidc_persisted_config_is_live_and_fails_closed(
    client: AsyncClient,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = SettingsStoreService(uow, config=settings)
    await service.update_settings(
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": "https://issuer.example.test",
            "oidc_client_id": "client",
            "oidc_redirect_uri": "https://app.example.test/api/auth/oidc/callback",
        }
    )
    gated = await client.get("/api/shows")
    assert gated.status_code == 401, gated.text
    assert gated.json()["code"] == "auth_required"

    # Changing stored config applies live; disabling restores DD1 pass-through.
    await service.update_settings(values={"oidc_enabled": False})
    allowed = await client.get("/api/shows")
    assert allowed.status_code == 200, allowed.text

    # Enabled but misconfigured fails closed (503 auth_misconfigured).
    await service.update_settings(
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": "",
            "oidc_client_id": "",
            "oidc_redirect_uri": "",
        }
    )
    misconfigured = await client.get("/api/shows")
    assert misconfigured.status_code == 503, misconfigured.text
    assert misconfigured.json()["code"] == "auth_misconfigured"
    probe = await client.get("/api/auth/session")
    assert probe.json()["auth_enabled"] is True
    assert probe.json()["authenticated"] is False

    # A stored OIDC secret that cannot be decrypted (key missing) fails closed
    # without leaking ciphertext or dropping the gate.
    await service.update_settings(
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": "https://issuer.example.test",
            "oidc_client_id": "client",
            "oidc_redirect_uri": "https://app.example.test/api/auth/oidc/callback",
        },
        secrets={"oidc_client_secret": "OIDC-SECRET-SENTINEL"},
    )
    monkeypatch.setattr(settings, "settings_key", SecretStr(""))
    unavailable = await client.get("/api/shows")
    assert unavailable.status_code == 503, unavailable.text
    assert unavailable.json()["code"] == "auth_unavailable"
    assert "OIDC-SECRET-SENTINEL" not in unavailable.text


@pytest.mark.slow
async def test_first_request_lazy_legacy_import_and_s3_settings_endpoint(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _reset_store(uow, complete=False)
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-10T00:00:00Z",
                "s3_endpoint_url": "https://legacy.example.test:9000",
                "s3_bucket": "legacy-bucket",
                "s3_region": "us-east-1",
                "s3_addressing_style": "path",
            }
        ),
        encoding="utf-8",
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "s3_access_key").write_text("LEGACY-AKID\n", encoding="utf-8")
    (secrets_dir / "s3_secret_key").write_text("LEGACY-SECRET\n", encoding="utf-8")
    monkeypatch.setattr(settings, "config_dir", tmp_path)

    response = await client.get("/api/settings/s3")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["setup_complete"] is True
    assert body["s3_bucket"] == "legacy-bucket"
    assert body["s3_configured"] is True
    assert body["access_key_present"] is True
    assert body["secret_key_present"] is True
    assert "LEGACY-AKID" not in response.text
    assert "LEGACY-SECRET" not in response.text


async def test_update_settings_validates_merged_state_and_is_all_or_nothing(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    await _reset_store(uow)
    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)

    pair = await service.update_settings(values={"lock_ttl_ms": 1000, "lock_heartbeat_s": 0.5})
    assert pair.values["lock_ttl_ms"] == 1000
    assert pair.values["lock_heartbeat_s"] == pytest.approx(0.5)

    # Lone TTL against the stored heartbeat is rejected atomically.
    before = await service.current_snapshot(cfg, force=True)
    with pytest.raises(SettingsValidationError) as lone:
        await service.update_settings(values={"lock_ttl_ms": 400, "match_floor": 0.99})
    assert "lock_heartbeat_s" in lone.value.fields
    after = await service.current_snapshot(cfg, force=True)
    assert after.revision == before.revision
    assert after.values["lock_ttl_ms"] == 1000
    assert after.values["lock_heartbeat_s"] == pytest.approx(0.5)
    assert "match_floor" not in after.values

    # Updating only the heartbeat is validated against the stored TTL.
    updated = await service.update_settings(values={"lock_heartbeat_s": 0.25})
    assert updated.values["lock_heartbeat_s"] == pytest.approx(0.25)
    with pytest.raises(SettingsValidationError) as bad:
        await service.update_settings(values={"lock_heartbeat_s": 2.0})
    assert "lock_heartbeat_s" in bad.value.fields
    assert (await service.current_snapshot(cfg, force=True)).values[
        "lock_heartbeat_s"
    ] == pytest.approx(0.25)


async def test_legacy_import_merges_pair_and_skips_invalid_combinations_names_only(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _reset_store(uow)
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "lock_ttl_ms": 1000,
                "lock_heartbeat_s": 0.5,
                "export_max_bytes": 0,
            }
        ),
        encoding="utf-8",
    )
    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    logger = logging.getLogger("dossier.settings")
    was_disabled = logger.disabled
    logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.settings"):
            result = await service.import_legacy_if_needed(cfg, apply_after=True)
    finally:
        logger.disabled = was_disabled

    assert "lock_ttl_ms" in result.imported_settings
    assert "lock_heartbeat_s" in result.imported_settings
    assert "export_max_bytes" not in result.imported_settings
    assert any("export_max_bytes" in problem for problem in result.problems)
    assert cfg.lock_ttl_ms == 1000
    assert cfg.lock_heartbeat_s == pytest.approx(0.5)
    assert all(problem.strip() != "0" for problem in result.problems)


async def test_refresh_retries_legacy_import_after_transient_failure(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.settings_errors import SettingsStoreUnavailableError
    from app.core.settings_runtime import legacy_import_attempted, reset_runtime_settings_state

    reset_runtime_settings_state()
    await _reset_store(uow)
    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    original = service.import_legacy_if_needed
    calls = {"count": 0}

    async def flaky(config=None, *, actor="legacy-import", apply_after=True):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        if calls["count"] == 1:
            raise SettingsStoreUnavailableError()
        return await original(config, actor=actor, apply_after=apply_after)

    monkeypatch.setattr(service, "import_legacy_if_needed", flaky)
    with pytest.raises(SettingsStoreUnavailableError):
        await service.refresh_live(cfg, ensure_legacy=True)
    assert legacy_import_attempted() is False
    await service.refresh_live(cfg, ensure_legacy=True)
    assert legacy_import_attempted() is True
    assert calls["count"] == 2


async def test_trusted_hosts_refresh_first_request_change_and_clear(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    from app.core.settings_runtime import reset_runtime_settings_state

    reset_runtime_settings_state()
    await uow.session.execute(text("DELETE FROM settings_values WHERE key = 'trusted_hosts'"))
    await uow.session.execute(
        text(
            "INSERT INTO settings_values (key, value, updated_by) "
            "VALUES ('trusted_hosts', CAST(:value AS jsonb), 'test')"
        ),
        {"value": json.dumps(["dossier.example.test"])},
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    reset_runtime_settings_state()

    # First request refreshes the stored host list before the host gate.
    # (/health is exempt from the store refresh by design, so a gated path
    # exercises the persisted-host behavior.)
    first = await client.get("/api/auth/session", headers={"Host": "dossier.example.test"})
    assert first.status_code == 200, first.text

    await uow.session.execute(
        text(
            "UPDATE settings_values SET value = CAST(:value AS jsonb), updated_at = now() "
            "WHERE key = 'trusted_hosts'"
        ),
        {"value": json.dumps(["new.example.test"])},
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    stale = await client.get("/api/auth/session", headers={"Host": "dossier.example.test"})
    assert stale.status_code == 400, stale.text
    fresh = await client.get("/api/auth/session", headers={"Host": "new.example.test"})
    assert fresh.status_code == 200, fresh.text

    await uow.session.execute(text("DELETE FROM settings_values WHERE key = 'trusted_hosts'"))
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    cleared = await client.get("/api/auth/session", headers={"Host": "new.example.test"})
    assert cleared.status_code == 400, cleared.text
    loopback = await client.get("/api/auth/session", headers={"Host": "localhost"})
    assert loopback.status_code == 200, loopback.text


async def test_update_settings_releases_read_transaction(uow: UnitOfWork, tmp_path: Path) -> None:
    await _reset_store(uow)
    cfg = _cfg(tmp_path)
    service = SettingsStoreService(uow, config=cfg)
    await service.update_settings(values={"match_floor": 0.7})
    # update_settings must not leave an idle autobegun transaction on the UoW.
    assert uow.session.in_transaction() is False


def test_sync_loader_reads_committed_postgres_snapshot() -> None:
    snapshot = read_snapshot_sync(Settings(_env_file=None))
    assert snapshot.revision >= 0
    assert snapshot.setup_complete is True


def test_sync_refresh_imports_legacy_once_and_defers_without_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import create_engine, text
    from sqlalchemy.pool import NullPool

    from app.core.settings_sync import refresh_runtime_settings_sync
    from tests.conftest import TEST_DATABASE_URL

    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-10T00:00:00Z",
                "s3_endpoint_url": "https://legacy.example.test:9000",
                "s3_bucket": "legacy-bucket",
                "datasets_dir": "/legacy/datasets",
                "lock_ttl_ms": 1000,
                "lock_heartbeat_s": 0.5,
                "export_max_bytes": 0,
            }
        ),
        encoding="utf-8",
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "s3_access_key").write_text("LEGACY-ACCESS-SENTINEL\n", encoding="utf-8")
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))

    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            baseline = tuple(
                connection.execute(
                    text(
                        "SELECT revision, setup_completed_at, legacy_imported_at, "
                        "updated_at, updated_by FROM settings_state WHERE id = 1"
                    )
                ).one()
            )
            connection.execute(
                text("DELETE FROM settings_values WHERE updated_by = 'legacy-import'")
            )
            connection.execute(
                text("DELETE FROM settings_secrets WHERE updated_by = 'legacy-import'")
            )
            connection.execute(
                text(
                    "UPDATE settings_state SET setup_completed_at = NULL, "
                    "legacy_imported_at = NULL WHERE id = 1"
                )
            )
        try:
            cfg = _cfg(tmp_path)
            snapshot = refresh_runtime_settings_sync(cfg)

            # The import consumed the setup marker and bumped the revision once
            # atomically with the legacy-import marker.
            assert snapshot.revision == baseline[0] + 1
            assert snapshot.setup_completed_at == datetime(2026, 12, 10, tzinfo=UTC)
            assert snapshot.legacy_imported_at is not None
            assert snapshot.values["s3_bucket"] == "legacy-bucket"
            assert snapshot.values["datasets_dir"] == Path("/legacy/datasets")
            assert snapshot.values["lock_ttl_ms"] == 1000
            assert snapshot.values["lock_heartbeat_s"] == pytest.approx(0.5)
            assert "export_max_bytes" not in snapshot.values
            assert snapshot.secrets == {"s3_access_key": "LEGACY-ACCESS-SENTINEL"}
            with engine.connect() as connection:
                state = connection.execute(
                    text("SELECT revision, updated_by FROM settings_state WHERE id = 1")
                ).one()
            assert state[0] == baseline[0] + 1
            assert state[1] == "legacy-import"

            # Second refresh is idempotent and never overrides stored values.
            (tmp_path / "settings.json").write_text(
                json.dumps({"schema_version": 1, "s3_bucket": "changed-bucket"}),
                encoding="utf-8",
            )
            again = refresh_runtime_settings_sync(cfg)
            assert again.revision == snapshot.revision
            assert again.values["s3_bucket"] == "legacy-bucket"

            # Missing encryption key defers the whole import with no rows or marker.
            with engine.begin() as connection:
                connection.execute(
                    text("DELETE FROM settings_values WHERE updated_by = 'legacy-import'")
                )
                connection.execute(
                    text("DELETE FROM settings_secrets WHERE updated_by = 'legacy-import'")
                )
                connection.execute(
                    text(
                        "UPDATE settings_state SET setup_completed_at = NULL, "
                        "legacy_imported_at = NULL, revision = :revision WHERE id = 1"
                    ),
                    {"revision": baseline[0]},
                )
            keyless_cfg = _cfg(tmp_path, settings_key="")
            deferred = refresh_runtime_settings_sync(keyless_cfg)
            assert deferred.legacy_imported_at is None
            assert deferred.setup_completed_at is None
            assert "s3_bucket" not in deferred.values
            assert deferred.secrets == {}
            with engine.connect() as connection:
                state = connection.execute(
                    text(
                        "SELECT revision, legacy_imported_at, setup_completed_at "
                        "FROM settings_state WHERE id = 1"
                    )
                ).one()
                rows = connection.execute(
                    text("SELECT count(*) FROM settings_values WHERE updated_by = 'legacy-import'")
                ).scalar_one()
            assert state[0] == baseline[0]
            assert state[1] is None
            assert state[2] is None
            assert rows == 0
        finally:
            with engine.begin() as connection:
                connection.execute(
                    text("DELETE FROM settings_values WHERE updated_by = 'legacy-import'")
                )
                connection.execute(
                    text("DELETE FROM settings_secrets WHERE updated_by = 'legacy-import'")
                )
                connection.execute(
                    text(
                        "UPDATE settings_state SET revision = :revision, "
                        "setup_completed_at = :setup_completed_at, "
                        "legacy_imported_at = :legacy_imported_at, "
                        "updated_at = :updated_at, updated_by = :updated_by WHERE id = 1"
                    ),
                    {
                        "revision": baseline[0],
                        "setup_completed_at": baseline[1],
                        "legacy_imported_at": baseline[2],
                        "updated_at": baseline[3],
                        "updated_by": baseline[4],
                    },
                )
    finally:
        engine.dispose()
