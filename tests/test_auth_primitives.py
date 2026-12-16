"""Unit tests for framework-free session/CSRF/cookie primitives."""

from __future__ import annotations

import hashlib

import pytest

from app.core import auth


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def test_constants_match_the_auth_contract() -> None:
    assert auth.SESSION_COOKIE == "dossier_session"
    assert auth.CSRF_HEADER == "X-CSRF-Token"
    assert auth.SESSION_IDLE_SECONDS == 43_200
    assert auth.SESSION_MAX_SECONDS == 604_800
    assert auth.SESSION_TOUCH_SECONDS == 60


def test_new_session_token_is_random_url_safe_and_hashed_for_storage() -> None:
    first = auth.new_session_token()
    second = auth.new_session_token()

    assert first != second
    assert len(first) >= 40
    assert "=" not in first
    assert first.replace("-", "").replace("_", "").isalnum()

    digest = auth.hash_session_token(first)
    assert digest == hashlib.sha256(first.encode("utf-8")).hexdigest()
    assert len(digest) == 64
    assert digest != first
    assert digest != auth.hash_session_token(second)
    # Unicode input is hashed as UTF-8 without raising.
    assert (
        auth.hash_session_token("t\u00f6ken") == hashlib.sha256("t\u00f6ken".encode()).hexdigest()
    )


def test_new_csrf_token_is_random_url_safe() -> None:
    first = auth.new_csrf_token()
    second = auth.new_csrf_token()

    assert first != second
    assert len(first) >= 40
    assert "=" not in first
    assert first.replace("-", "").replace("_", "").isalnum()


def test_constant_time_equals_handles_ascii_unicode_and_non_strings() -> None:
    assert auth.constant_time_equals("abc", "abc") is True
    assert auth.constant_time_equals("abc", "abd") is False
    assert auth.constant_time_equals("h\u00e9llo", "h\u00e9llo") is True
    assert auth.constant_time_equals("h\u00e9llo", "hello") is False
    assert auth.constant_time_equals("", "") is True
    assert auth.constant_time_equals(None, None) is False
    assert auth.constant_time_equals("abc", None) is False
    assert auth.constant_time_equals(b"abc", "abc") is False


def test_cookie_secure_for_honors_override_and_scheme() -> None:
    assert auth.cookie_secure_for(False, "http") is False
    assert auth.cookie_secure_for(False, "https") is True
    assert auth.cookie_secure_for(False, "HTTPS") is True
    assert auth.cookie_secure_for(False, " https ") is True
    assert auth.cookie_secure_for(True, "http") is True
    assert auth.cookie_secure_for(True, "https") is True


def test_cookie_args_are_httponly_lax_root_and_honor_secure() -> None:
    assert auth.cookie_args(max_age=300, secure=False) == {
        "path": "/",
        "max_age": 300,
        "httponly": True,
        "secure": False,
        "samesite": "lax",
    }
    assert auth.cookie_args(max_age=604_800, secure=True) == {
        "path": "/",
        "max_age": 604_800,
        "httponly": True,
        "secure": True,
        "samesite": "lax",
    }
    assert auth.clear_cookie_args(secure=True) == {
        "path": "/",
        "max_age": 0,
        "httponly": True,
        "secure": True,
        "samesite": "lax",
    }
