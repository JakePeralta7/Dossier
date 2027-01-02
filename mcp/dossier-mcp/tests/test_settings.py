"""Settings parsing: environment only, secure defaults and secret reprs."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from dossier_mcp.settings import Settings, env_bool, load_settings

URL = "https://dossier.invalid"
HTTP_URL = "http://127.0.0.1:8080"
TOKEN = "dos_test_token"


def test_defaults_are_secure_and_token_less() -> None:
    settings = load_settings({"DOSSIER_URL": URL})
    assert settings.url == URL
    assert settings.read_only is True
    assert settings.timeout == 30.0
    assert settings.max_rows == 100
    assert settings.token_configured is False
    assert settings.allow_insecure_http is False
    assert settings.allow_private_network is False


def test_url_is_required() -> None:
    with pytest.raises(RuntimeError, match="DOSSIER_URL is required"):
        load_settings({})


@pytest.mark.parametrize(
    "url",
    [
        "relative/path",
        "ftp://example.test",
        "http://",
        "http://user:secret@127.0.0.1:8080",
        "http://127.0.0.1:8080?token=x",
        "http://127.0.0.1:8080/api/v2",
        "http://127.0.0.1:8080/api/v1/shows",
        "http://127.0.0.1:abc",
    ],
)
def test_url_is_validated(url: str) -> None:
    with pytest.raises(RuntimeError, match="DOSSIER_URL"):
        load_settings({"DOSSIER_URL": url})


def test_plain_http_url_requires_explicit_opt_in() -> None:
    """Behavior: plain-http DOSSIER_URL is rejected without explicit HTTP opt-in.
    Failure: MCP silently accepts cleartext transport without operator opt-in.
    """
    with pytest.raises(RuntimeError, match="DOSSIER_ALLOW_INSECURE_HTTP=true"):
        load_settings({"DOSSIER_URL": HTTP_URL})
    with pytest.raises(RuntimeError, match="plain http"):
        load_settings({"DOSSIER_URL": HTTP_URL, "DOSSIER_ALLOW_INSECURE_HTTP": "false"})


def test_plain_http_url_works_with_explicit_opt_in() -> None:
    """Behavior: plain-http URL is accepted when DOSSIER_ALLOW_INSECURE_HTTP=true is explicit.
    Failure: legitimate self-hosted HTTP deployments cannot opt in.
    """
    settings = load_settings({"DOSSIER_URL": HTTP_URL, "DOSSIER_ALLOW_INSECURE_HTTP": "true"})
    assert settings.url == HTTP_URL
    assert settings.allow_insecure_http is True


def test_private_network_flag_is_parsed() -> None:
    """Behavior: DOSSIER_ALLOW_PRIVATE_NETWORK is parsed into settings as an explicit opt-in.
    Failure: private-network opt-in is ignored, breaking LAN deployments.
    """
    settings = load_settings(
        {
            "DOSSIER_URL": HTTP_URL,
            "DOSSIER_ALLOW_INSECURE_HTTP": "true",
            "DOSSIER_ALLOW_PRIVATE_NETWORK": "true",
        }
    )
    assert settings.allow_private_network is True


def test_private_network_opt_in_does_not_bypass_http_opt_in() -> None:
    """Behavior: private-network opt-in does not permit plain HTTP without HTTP opt-in.
    Failure: unsafe HTTP+private combo slips through via unrelated flag.
    """
    with pytest.raises(RuntimeError, match="DOSSIER_ALLOW_INSECURE_HTTP=true"):
        load_settings(
            {
                "DOSSIER_URL": HTTP_URL,
                "DOSSIER_ALLOW_PRIVATE_NETWORK": "true",
            }
        )


@pytest.mark.parametrize("name", ["DOSSIER_ALLOW_INSECURE_HTTP", "DOSSIER_ALLOW_PRIVATE_NETWORK"])
def test_network_opt_in_flags_reject_garbage(name: str) -> None:
    """Behavior: invalid network opt-in flag values fail closed with a clear error.
    Failure: garbage env value silently enables/disables a security-sensitive opt-in.
    """
    with pytest.raises(RuntimeError, match=name):
        load_settings({"DOSSIER_URL": URL, name: "maybe"})


@pytest.mark.parametrize(
    "url",
    [
        "https://dossier.invalid/api/v1",
        "https://dossier.invalid/dossier/api/v1",
    ],
)
def test_api_url_with_a_deployment_prefix_is_accepted(url: str) -> None:
    assert load_settings({"DOSSIER_URL": url}).url == url


def test_http_api_url_with_prefix_requires_explicit_opt_in() -> None:
    """Behavior: prefixed plain-http /api/v1 URL still requires explicit HTTP opt-in.
    Failure: path-prefixed HTTP URL bypasses insecure-transport guard.
    """
    with pytest.raises(RuntimeError, match="DOSSIER_ALLOW_INSECURE_HTTP=true"):
        load_settings({"DOSSIER_URL": "http://127.0.0.1:8080/api/v1"})


def test_http_api_url_with_prefix_works_with_explicit_opt_in() -> None:
    """Behavior: prefixed plain-http /api/v1 URL works when HTTP opt-in is explicit.
    Failure: valid prefixed LAN HTTP deployment cannot be configured.
    """
    settings = load_settings(
        {
            "DOSSIER_URL": "http://127.0.0.1:8080/api/v1",
            "DOSSIER_ALLOW_INSECURE_HTTP": "true",
        }
    )
    assert settings.url == "http://127.0.0.1:8080/api/v1"


def test_token_is_never_in_the_repr() -> None:
    settings = load_settings({"DOSSIER_URL": URL, "DOSSIER_API_TOKEN": TOKEN})
    assert settings.token_configured is True
    assert TOKEN not in repr(settings)
    assert "replace-me" not in repr(settings)


def test_writes_require_a_token() -> None:
    with pytest.raises(RuntimeError, match="DOSSIER_API_TOKEN is required"):
        load_settings({"DOSSIER_URL": URL, "DOSSIER_READ_ONLY": "false"})


def test_writes_with_a_token_are_allowed() -> None:
    settings = load_settings(
        {"DOSSIER_URL": URL, "DOSSIER_READ_ONLY": "false", "DOSSIER_API_TOKEN": TOKEN}
    )
    assert settings.read_only is False
    assert settings.token_configured is True


@pytest.mark.parametrize("raw", ["1", "true", "YES", "on"])
def test_boolean_true_spellings(raw: str) -> None:
    assert env_bool("FLAG", {"FLAG": raw}, False) is True


@pytest.mark.parametrize("raw", ["0", "false", "NO", "off"])
def test_boolean_false_spellings(raw: str) -> None:
    assert env_bool("FLAG", {"FLAG": raw}, True) is False


def test_boolean_rejects_garbage() -> None:
    with pytest.raises(RuntimeError, match="FLAG"):
        env_bool("FLAG", {"FLAG": "maybe"}, True)


@pytest.mark.parametrize("raw", ["0", "-1", "nan", "inf", "121", "abc"])
def test_timeout_is_bounded(raw: str) -> None:
    with pytest.raises(RuntimeError, match="DOSSIER_TIMEOUT"):
        load_settings({"DOSSIER_URL": URL, "DOSSIER_TIMEOUT": raw})


def test_timeout_accepts_the_ceiling() -> None:
    assert load_settings({"DOSSIER_URL": URL, "DOSSIER_TIMEOUT": "120"}).timeout == 120.0


@pytest.mark.parametrize("raw", ["0", "-3", "abc"])
def test_max_rows_is_positive(raw: str) -> None:
    with pytest.raises(RuntimeError, match="DOSSIER_MAX_ROWS"):
        load_settings({"DOSSIER_URL": URL, "DOSSIER_MAX_ROWS": raw})


def test_max_rows_override() -> None:
    assert load_settings({"DOSSIER_URL": URL, "DOSSIER_MAX_ROWS": "7"}).max_rows == 7


def test_settings_is_frozen() -> None:
    settings = Settings(url=URL)
    with pytest.raises(FrozenInstanceError):
        settings.url = "http://other"  # type: ignore[misc]
