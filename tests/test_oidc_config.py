"""Optional OIDC auth configuration: defaults, blank handling, env-only exclusions."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.config import PERSISTED_FIELDS, PERSISTED_SECRET_FIELDS, Settings
from app.core.settings_legacy import gather_legacy_sources
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    reset_runtime_settings_state,
)

ISSUER = "https://issuer.example.test"
REDIRECT = "https://app.example.test/api/auth/oidc/callback"

_OIDC_ENV_VARS = (
    "DOSSIER_OIDC_ENABLED",
    "DOSSIER_OIDC_ISSUER_URL",
    "DOSSIER_OIDC_CLIENT_ID",
    "DOSSIER_OIDC_CLIENT_SECRET",
    "DOSSIER_OIDC_REDIRECT_URI",
    "DOSSIER_OIDC_ALLOWED_GROUPS",
    "DOSSIER_COOKIE_SECURE",
    "DOSSIER_CONFIG_DIR",
)


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in _OIDC_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)


def _settings(tmp_path: Path, **values: Any) -> Settings:
    return Settings(_env_file=None, config_dir=tmp_path, **values)


def test_oidc_defaults_are_off_and_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)

    settings = _settings(tmp_path)

    assert settings.oidc_enabled is False
    assert settings.oidc_issuer_url == ""
    assert settings.oidc_client_id == ""
    assert settings.oidc_client_secret.get_secret_value() == ""
    assert settings.oidc_redirect_uri == ""
    assert settings.oidc_allowed_groups == []
    assert settings.cookie_secure is False
    assert settings.oidc_configured is False
    assert settings.auth_enabled is False
    assert settings.auth_misconfigured is False
    assert settings.oidc_missing_settings == ()


def test_oidc_configured_requires_enabled_and_required_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)

    configured = _settings(
        tmp_path,
        oidc_enabled=True,
        oidc_issuer_url=ISSUER,
        oidc_client_id="client",
        oidc_redirect_uri=REDIRECT,
    )
    assert configured.oidc_configured is True
    assert configured.auth_enabled is True
    assert configured.auth_misconfigured is False
    assert configured.oidc_missing_settings == ()
    # Public PKCE clients need no client secret.
    assert configured.oidc_client_secret.get_secret_value() == ""

    # Disabled wins even when every provider field is present.
    disabled = _settings(
        tmp_path,
        oidc_enabled=False,
        oidc_issuer_url=ISSUER,
        oidc_client_id="client",
        oidc_redirect_uri=REDIRECT,
    )
    assert disabled.oidc_configured is False
    assert disabled.auth_enabled is False
    assert disabled.auth_misconfigured is False


@pytest.mark.parametrize(
    ("missing_field", "expected_name"),
    [
        ("oidc_issuer_url", "oidc_issuer_url"),
        ("oidc_client_id", "oidc_client_id"),
        ("oidc_redirect_uri", "oidc_redirect_uri"),
    ],
)
@pytest.mark.parametrize("blank", ["", "   "])
def test_oidc_enabled_with_missing_required_field_is_misconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_field: str,
    expected_name: str,
    blank: str,
) -> None:
    _clear_env(monkeypatch)
    values: dict[str, Any] = {
        "oidc_enabled": True,
        "oidc_issuer_url": ISSUER,
        "oidc_client_id": "client",
        "oidc_redirect_uri": REDIRECT,
    }
    values[missing_field] = blank

    settings = _settings(tmp_path, **values)

    assert settings.oidc_configured is False
    assert settings.auth_enabled is True
    assert settings.auth_misconfigured is True
    assert settings.oidc_missing_settings == (expected_name,)


def test_oidc_text_fields_are_stripped_and_blank_equals_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)

    settings = _settings(
        tmp_path,
        oidc_enabled=True,
        oidc_issuer_url=f"  {ISSUER}  ",
        oidc_client_id="  client  ",
        oidc_redirect_uri=f"  {REDIRECT}  ",
        oidc_client_secret="  top-secret  ",
        oidc_allowed_groups=[" admins ", "  ", "reviewers"],
    )

    assert settings.oidc_issuer_url == ISSUER
    assert settings.oidc_client_id == "client"
    assert settings.oidc_redirect_uri == REDIRECT
    assert settings.oidc_client_secret.get_secret_value() == "top-secret"
    assert settings.oidc_allowed_groups == ["admins", "reviewers"]

    blank = _settings(tmp_path, oidc_client_secret="   ")
    assert blank.oidc_client_secret.get_secret_value() == ""


def test_oidc_client_secret_is_masked_in_repr_and_str(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    sentinel = "SECRET-SENTINEL-VALUE"

    settings = _settings(tmp_path, oidc_client_secret=sentinel)

    assert settings.oidc_client_secret.get_secret_value() == sentinel
    assert sentinel not in repr(settings)
    assert sentinel not in str(settings)
    assert sentinel not in repr(settings.oidc_client_secret)


def test_oidc_explicit_init_csv_groups_blank_and_bool_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    # Persisted runtime fields ignore environment variables now.
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "true")
    monkeypatch.setenv("DOSSIER_OIDC_ISSUER_URL", ISSUER)
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_ID", "client")
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_SECRET", "env-secret")
    monkeypatch.setenv("DOSSIER_OIDC_REDIRECT_URI", REDIRECT)
    monkeypatch.setenv("DOSSIER_OIDC_ALLOWED_GROUPS", " admins, , reviewers ")
    monkeypatch.setenv("DOSSIER_COOKIE_SECURE", "true")
    from_env = _settings(tmp_path)
    assert from_env.oidc_enabled is False
    assert from_env.oidc_issuer_url == ""
    assert from_env.oidc_client_secret.get_secret_value() == ""
    assert from_env.cookie_secure is False

    settings = _settings(
        tmp_path,
        oidc_enabled=True,
        oidc_issuer_url=ISSUER,
        oidc_client_id="client",
        oidc_client_secret="explicit-secret",
        oidc_redirect_uri=REDIRECT,
        oidc_allowed_groups=" admins, , reviewers ",
        cookie_secure=True,
    )
    assert settings.oidc_enabled is True
    assert settings.oidc_configured is True
    assert settings.oidc_client_secret.get_secret_value() == "explicit-secret"
    assert settings.oidc_allowed_groups == ["admins", "reviewers"]
    assert settings.cookie_secure is True

    # Blank explicit values mean unset.
    blank = _settings(
        tmp_path,
        oidc_enabled=False,
        cookie_secure=False,
        oidc_issuer_url="",
        oidc_allowed_groups="",
    )
    assert blank.oidc_enabled is False
    assert blank.cookie_secure is False
    assert blank.oidc_issuer_url == ""
    assert blank.oidc_allowed_groups == []


def test_oidc_fields_are_persisted_and_file_is_import_source_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    oidc_fields = {
        "oidc_enabled",
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_redirect_uri",
        "oidc_allowed_groups",
        "cookie_secure",
    }
    assert oidc_fields <= PERSISTED_FIELDS
    assert "oidc_client_secret" in PERSISTED_SECRET_FIELDS

    persisted = tmp_path / "settings.json"
    persisted.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-16T00:00:00Z",
                "s3_bucket": "kept-bucket",
                "oidc_enabled": True,
                "oidc_issuer_url": ISSUER,
                "oidc_client_id": "client",
                "oidc_redirect_uri": REDIRECT,
                "oidc_allowed_groups": ["admins"],
                "cookie_secure": True,
            }
        ),
        encoding="utf-8",
    )
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "oidc_client_secret").write_text("file-secret\n", encoding="utf-8")

    # Settings never reads the legacy file or env directly.
    settings = Settings(_env_file=None, config_dir=tmp_path)
    assert settings.s3_bucket == ""
    assert settings.oidc_enabled is False
    assert settings.auth_enabled is False

    # The one-time importer reads the legacy file/secret files, names only.
    sources = gather_legacy_sources(settings)
    assert sources.values["oidc_enabled"] is True
    assert sources.values["oidc_issuer_url"] == ISSUER
    assert sources.values["s3_bucket"] == "kept-bucket"
    assert sources.secrets["oidc_client_secret"] == "file-secret"
    assert sources.setup_completed_at == "2026-12-16T00:00:00Z"


def test_oidc_snapshot_apply_enables_and_clears_live_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    reset_runtime_settings_state()
    settings = Settings(_env_file=None, config_dir=tmp_path)
    snapshot = PersistedSnapshot(
        revision=1,
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": ISSUER,
            "oidc_client_id": "client",
            "oidc_redirect_uri": REDIRECT,
            "oidc_allowed_groups": ["admins"],
        },
        secrets={"oidc_client_secret": "stored-secret"},
        secret_keys=frozenset({"oidc_client_secret"}),
        setup_completed_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    apply_snapshot_to_settings(snapshot, settings)
    assert settings.auth_enabled is True
    assert settings.oidc_configured is True
    assert settings.oidc_client_secret.get_secret_value() == "stored-secret"
    assert settings.cookie_secure is False

    cleared = PersistedSnapshot(revision=2, values={"oidc_enabled": False}, secrets={})
    apply_snapshot_to_settings(cleared, settings)
    assert settings.auth_enabled is False
    assert settings.oidc_client_secret.get_secret_value() == ""
    assert settings.oidc_allowed_groups == []


def test_oidc_stored_client_secret_unreadable_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    reset_runtime_settings_state()
    settings = Settings(_env_file=None, config_dir=tmp_path)
    snapshot = PersistedSnapshot(
        revision=1,
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": ISSUER,
            "oidc_client_id": "client",
            "oidc_redirect_uri": REDIRECT,
        },
        secret_keys=frozenset({"oidc_client_secret"}),
        secret_errors={"oidc_client_secret": "settings_key_missing"},
    )
    apply_snapshot_to_settings(snapshot, settings)
    assert settings.auth_enabled is True
    assert settings.oidc_configured is True
    assert settings.oidc_client_secret.get_secret_value() == ""
    assert settings.oidc_client_secret_unavailable is True


def test_oidc_missing_settings_lists_all_missing_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)

    settings = _settings(tmp_path, oidc_enabled=True)

    assert settings.oidc_missing_settings == (
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_redirect_uri",
    )
    assert settings.auth_misconfigured is True
