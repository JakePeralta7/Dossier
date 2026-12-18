"""DB-free characterization and ratchet tests for the settings runtime.

Red commit: the characterization cases record behavior that must survive the
refactor and pass on the pre-refactor base; the ratchet and the new-API cases
fail until the snapshot assembler and stored-secret resolver exist.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from app.config import Settings

KEY = "test-settings-key-" + "x" * 32
CORE = Path(__file__).resolve().parents[1] / "app" / "core"


def _config(**kwargs: object) -> Settings:
    return Settings(_env_file=None, settings_key=KEY, **kwargs)


def test_characterization_marker_tolerance_diverges() -> None:
    from app.core.settings_errors import SettingsValidationError
    from app.core.settings_sync import _coerce_marker
    from app.services.settings_store import _coerce_datetime

    assert _coerce_marker("bad") is None
    with pytest.raises(SettingsValidationError):
        _coerce_datetime("bad")


def test_characterization_setup_stored_secret_absent() -> None:
    from app.services.setup import _stored_secret

    assert _stored_secret(Settings(_env_file=None), access=True) is None


def test_characterization_storage_explicit_kwargs_win() -> None:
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


def test_characterization_storage_persisted_secret_error() -> None:
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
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


def test_ratchet_no_inline_decrypt_loops_remain() -> None:
    for name in ("settings_sync.py", "settings_store.py"):
        text = (CORE / name).read_text(encoding="utf-8")
        assert "decrypt_secret(" not in text
        assert "raw_secrets.items()" not in text


def test_forward_runtime_helpers_exist() -> None:
    from app.core.settings_errors import SettingsValidationError
    from app.core.settings_runtime import (
        StoredSecret,
        assemble_snapshot,
        coerce_marker,
        require_marker,
        resolve_stored_secret,
    )

    assert StoredSecret() == StoredSecret(value="", present=False, error=None)
    assert callable(assemble_snapshot)
    assert coerce_marker("bad") is None
    with pytest.raises(SettingsValidationError):
        require_marker("bad")
    assert resolve_stored_secret(Settings(_env_file=None), "s3_access_key").value == ""
