"""DB-free golden tests for the shared settings snapshot/secret primitives.

Covers the one snapshot assembler (used by both the sync and async readers),
the one stored-secret resolver (used by setup, storage and the settings API),
and the tolerant/strict marker parsers. No fixtures: runs with --noconftest.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.config import Settings
from app.core.settings_crypto import derive_fernet_key, encrypt_secret
from app.core.settings_errors import SettingsValidationError
from app.core.settings_runtime import (
    PersistedSnapshot,
    StoredSecret,
    apply_snapshot_to_settings,
    assemble_snapshot,
    coerce_marker,
    require_marker,
    reset_runtime_settings_state,
    resolve_stored_secret,
)

KEY = "test-settings-key-" + "x" * 32
ROOT = Path(__file__).resolve().parents[1]


def _config(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, settings_key=KEY, **kwargs)


# ------------------------------------------------------------ assemble_snapshot


def test_assemble_snapshot_decrypts_and_normalizes() -> None:
    snapshot = assemble_snapshot(
        _config(),
        values={"s3_bucket": "bucket", "match_floor": "0.7"},
        secrets={"s3_access_key": encrypt_secret(KEY, "access")},
        revision=7,
        setup_completed_at="2026-01-02T03:04:05Z",
        updated_by="actor",
    )

    assert snapshot.revision == 7
    assert snapshot.values == {"match_floor": 0.7, "s3_bucket": "bucket"}
    assert snapshot.secrets == {"s3_access_key": "access"}
    assert snapshot.secret_keys == frozenset({"s3_access_key"})
    assert snapshot.secret_errors == {}
    assert snapshot.setup_completed_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert snapshot.setup_complete is True
    assert snapshot.updated_by == "actor"


def test_assemble_snapshot_ignores_unknown_value_and_secret_keys() -> None:
    snapshot = assemble_snapshot(
        _config(),
        values={"s3_bucket": "bucket", "unknown_value": "x"},
        secrets={"unknown_secret": "x"},
    )

    assert snapshot.values == {"s3_bucket": "bucket"}
    assert snapshot.secrets == {}
    assert snapshot.secret_keys == frozenset()
    assert snapshot.secret_errors == {}


def test_assemble_snapshot_codes_unreadable_ciphertext() -> None:
    snapshot = assemble_snapshot(
        _config(),
        values={},
        secrets={"s3_access_key": "not-a-fernet-token"},
    )

    assert snapshot.secrets == {}
    assert snapshot.secret_keys == frozenset({"s3_access_key"})
    assert snapshot.secret_errors == {"s3_access_key": "settings_secret_unreadable"}


def test_assemble_snapshot_codes_empty_plaintext() -> None:
    empty_ciphertext = Fernet(derive_fernet_key(KEY)).encrypt(b"").decode("ascii")

    snapshot = assemble_snapshot(
        _config(),
        values={},
        secrets={"s3_secret_key": empty_ciphertext},
    )

    assert snapshot.secrets == {}
    assert snapshot.secret_keys == frozenset({"s3_secret_key"})
    assert snapshot.secret_errors == {"s3_secret_key": "settings_secret_unreadable"}


def test_assemble_snapshot_normalizes_markers() -> None:
    snapshot = assemble_snapshot(
        _config(),
        values={},
        secrets={},
        setup_completed_at="not-a-date",
        legacy_imported_at="2026-01-02T03:04:05Z",
        updated_at=datetime(2026, 1, 2),
    )

    assert snapshot.setup_completed_at is None
    assert snapshot.setup_complete is False
    assert snapshot.legacy_imported_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert snapshot.updated_at == datetime(2026, 1, 2, tzinfo=UTC)


def test_assemble_snapshot_rejects_invalid_values_without_echoing_them() -> None:
    with pytest.raises(SettingsValidationError) as excinfo:
        assemble_snapshot(
            _config(),
            values={"match_floor": "not-a-number"},
            secrets={},
        )

    assert "match_floor" in excinfo.value.fields
    assert "not-a-number" not in str(excinfo.value)


# ------------------------------------------------------------------- markers


def test_marker_policies() -> None:
    assert coerce_marker("not-a-date") is None
    assert coerce_marker(None) is None
    assert coerce_marker("") is None
    assert coerce_marker(123) is None
    assert coerce_marker("2026-01-02T03:04:05Z") == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert coerce_marker("2026-01-02T03:04:05+02:00") == datetime(2026, 1, 2, 1, 4, 5, tzinfo=UTC)
    assert coerce_marker(datetime(2026, 1, 2)) == datetime(2026, 1, 2, tzinfo=UTC)

    assert require_marker("2026-01-02T03:04:05Z") == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert require_marker(datetime(2026, 1, 2)) == datetime(2026, 1, 2, tzinfo=UTC)
    for bad in ("not-a-date", "", None):
        with pytest.raises(SettingsValidationError) as excinfo:
            require_marker(bad)
        assert excinfo.value.fields == {"setup_completed_at": "invalid value"}


# --------------------------------------------------------- resolve_stored_secret


def test_resolve_stored_secret_live_value_and_blank() -> None:
    cfg = _config(s3_access_key="  live  ", s3_secret_key="")

    assert resolve_stored_secret(cfg, "s3_access_key") == StoredSecret(
        value="live", present=True, error=None
    )
    assert resolve_stored_secret(cfg, "s3_secret_key") == StoredSecret()
    assert resolve_stored_secret(cfg, "missing_field") == StoredSecret()


def test_resolve_stored_secret_persisted_error_and_explicit_override() -> None:
    cfg = _config(s3_secret_key="")
    stored: dict[str, Any] = {
        "secret_keys": frozenset({"s3_secret_key"}),
        "secret_errors": {"s3_secret_key": "settings_key_missing"},
    }

    assert resolve_stored_secret(cfg, "s3_secret_key", **stored) == StoredSecret(
        value="", present=True, error="settings_key_missing"
    )
    assert resolve_stored_secret(
        cfg, "s3_secret_key", explicit=frozenset({"s3_secret_key"}), **stored
    ) == StoredSecret(value="", present=False, error=None)
    # An explicit set without this field does not hide the persisted state.
    assert resolve_stored_secret(
        cfg, "s3_secret_key", explicit=frozenset(), **stored
    ) == StoredSecret(value="", present=True, error="settings_key_missing")


def test_resolve_stored_secret_error_requires_persisted_key() -> None:
    cfg = _config()

    assert (
        resolve_stored_secret(
            cfg, "s3_access_key", secret_errors={"s3_access_key": "settings_key_missing"}
        )
        == StoredSecret()
    )


def test_resolve_stored_secret_snapshot_overrides_config_markers() -> None:
    cfg = _config()
    apply_snapshot_to_settings(
        PersistedSnapshot(
            secret_keys=frozenset({"s3_access_key"}),
            secret_errors={"s3_access_key": "settings_key_missing"},
        ),
        cfg,
    )
    try:
        state = resolve_stored_secret(
            cfg,
            "oidc_client_secret",
            secret_keys=frozenset({"oidc_client_secret"}),
            secret_errors={"oidc_client_secret": "settings_key_invalid"},
        )
        assert state == StoredSecret(value="", present=True, error="settings_key_invalid")
        assert (
            resolve_stored_secret(cfg, "s3_access_key", secret_keys=frozenset(), secret_errors={})
            == StoredSecret()
        )
    finally:
        reset_runtime_settings_state()


# -------------------------------------------------------- storage call site


def test_storage_resolution_prefers_explicit_kwargs() -> None:
    from app.storage import resolve_s3_config

    cfg = _config(
        s3_endpoint_url="https://explicit.example.test:9000",
        s3_bucket="explicit-bucket",
        s3_region="explicit-region",
        s3_addressing_style="virtual",
        s3_access_key="explicit-access",
        s3_secret_key="explicit-secret",
    )
    resolved = resolve_s3_config(cfg)

    assert resolved.endpoint_url == "https://explicit.example.test:9000"
    assert resolved.bucket == "explicit-bucket"
    assert resolved.access_key == SecretStr("explicit-access")
    assert resolved.secret_key == SecretStr("explicit-secret")
    assert resolved.secrets_error is None


def test_storage_resolution_reports_persisted_secret_error() -> None:
    from app.storage import resolve_s3_config

    reset_runtime_settings_state()
    cfg = _config()
    apply_snapshot_to_settings(
        PersistedSnapshot(
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
            secret_errors={
                "s3_access_key": "settings_key_missing",
                "s3_secret_key": "settings_key_missing",
            },
        ),
        cfg,
    )

    assert resolve_s3_config(cfg).secrets_error == "settings_key_missing"


# ---------------------------------------------------------------- ratchets


@pytest.mark.parametrize(
    "relative",
    [
        "app/core/settings_sync.py",
        "app/services/settings_store.py",
    ],
)
def test_no_inline_decrypt_loops_remain(relative: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")

    assert "decrypt_secret(" not in text
    assert "raw_secrets.items()" not in text


@pytest.mark.parametrize(
    ("relative", "shared_call"),
    [
        ("app/services/setup.py", "resolve_stored_secret("),
        ("app/storage/__init__.py", "resolve_stored_secret("),
        # The settings API resolves through the shared S3 draft primitive,
        # which itself calls the one stored-secret resolver.
        ("app/services/settings.py", "merge_s3_draft("),
    ],
)
def test_call_sites_use_the_shared_resolver(relative: str, shared_call: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")

    assert shared_call in text
