"""Optional OIDC auth configuration: defaults, blank handling, env-only exclusions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.config import PERSISTED_FIELDS, Settings, write_persisted_settings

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


def test_oidc_env_csv_groups_blank_and_bool_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "true")
    monkeypatch.setenv("DOSSIER_OIDC_ISSUER_URL", ISSUER)
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_ID", "client")
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_SECRET", "env-secret")
    monkeypatch.setenv("DOSSIER_OIDC_REDIRECT_URI", REDIRECT)
    monkeypatch.setenv("DOSSIER_OIDC_ALLOWED_GROUPS", " admins, , reviewers ")
    monkeypatch.setenv("DOSSIER_COOKIE_SECURE", "true")

    settings = _settings(tmp_path)

    assert settings.oidc_enabled is True
    assert settings.oidc_configured is True
    assert settings.oidc_client_secret.get_secret_value() == "env-secret"
    assert settings.oidc_allowed_groups == ["admins", "reviewers"]
    assert settings.cookie_secure is True

    # Blank env values mean unset (no parse errors, fall back to defaults).
    _clear_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "")
    monkeypatch.setenv("DOSSIER_COOKIE_SECURE", "   ")
    monkeypatch.setenv("DOSSIER_OIDC_ISSUER_URL", "")
    monkeypatch.setenv("DOSSIER_OIDC_ALLOWED_GROUPS", "")
    blank = _settings(tmp_path)
    assert blank.oidc_enabled is False
    assert blank.cookie_secure is False
    assert blank.oidc_issuer_url == ""
    assert blank.oidc_allowed_groups == []


def test_oidc_fields_are_env_only_and_excluded_from_persisted_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    oidc_fields = {
        "oidc_enabled",
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_client_secret",
        "oidc_redirect_uri",
        "oidc_allowed_groups",
        "cookie_secure",
    }
    assert PERSISTED_FIELDS.isdisjoint(oidc_fields)

    persisted = tmp_path / "settings.json"
    persisted.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-16T00:00:00Z",
                "s3_bucket": "kept-bucket",
                "oidc_enabled": True,
                "oidc_issuer_url": "https://evil.example.test",
                "oidc_client_id": "evil-client",
                "oidc_client_secret": "evil-secret",
                "oidc_redirect_uri": "https://evil.example.test/callback",
                "oidc_allowed_groups": ["evil-admins"],
                "cookie_secure": True,
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=None, config_dir=tmp_path)

    assert settings.s3_bucket == "kept-bucket"
    assert settings.oidc_enabled is False
    assert settings.oidc_issuer_url == ""
    assert settings.oidc_client_id == ""
    assert settings.oidc_client_secret.get_secret_value() == ""
    assert settings.oidc_redirect_uri == ""
    assert settings.oidc_allowed_groups == []
    assert settings.cookie_secure is False
    assert settings.auth_enabled is False

    with pytest.raises(ValueError, match="oidc_enabled"):
        write_persisted_settings(tmp_path, {"oidc_enabled": True})


def test_oidc_env_still_enables_when_persisted_file_has_bogus_oidc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    persisted = tmp_path / "settings.json"
    persisted.write_text(
        json.dumps({"schema_version": 1, "oidc_enabled": False}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "true")

    settings = Settings(_env_file=None, config_dir=tmp_path)

    assert settings.auth_enabled is True
    assert settings.oidc_configured is False
    assert settings.auth_misconfigured is True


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
