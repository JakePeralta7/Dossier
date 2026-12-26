"""EAB-1 ratchet: Dossier consumes the exact-pinned shared auth package.

The framework-free auth primitives that used to be duplicated locally
(constant-time text compare, session-token mint/hash, cookie attribute
dictionaries, setup-token policy) now come from ``quoin_auth``. This pins the
exact version and the package symbols, so an unpinned bump or a local
reimplementation fails here.
"""

from __future__ import annotations

import inspect
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import quoin_auth

from app.core import auth
from app.services import edit_sessions
from app.services import setup as setup_service
from app.services.setup import SetupAuthState

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def test_quoin_auth_is_exactly_pinned_and_runtime_only() -> None:
    project = _pyproject()["project"]
    runtime = [str(item) for item in project.get("dependencies", [])]
    matching = [item for item in runtime if _dependency_name(item) == "quoin-auth"]
    assert matching == ["quoin-auth==0.1.0"]
    dev = project["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "quoin-auth" for item in dev)


def test_lockfile_pins_the_published_quoin_auth_artifact() -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "quoin-auth"' in lock
    assert "quoin_auth-0.1.0-py3-none-any.whl" in lock
    entry = lock.split('[[package]]\nname = "quoin-auth"', 1)[1].split("[[package]]", 1)[0]
    assert 'version = "0.1.0"' in entry
    assert 'source = { registry = "https://pypi.org/simple" }' in entry


def test_host_uses_package_primitives_without_local_reimplementation() -> None:
    # Identity: the host re-exports the package objects.
    assert auth.constant_time_equals is quoin_auth.constant_time_equals
    assert auth.hash_session_token is quoin_auth.hash_session_token
    assert auth.new_session_token is quoin_auth.new_session_token
    # Thin policy adapters keep Dossier's public signatures and defaults.
    assert auth.cookie_args(max_age=60, secure=True) == quoin_auth.cookie_args(
        max_age=60, httponly=True, secure=True, samesite="lax", path="/"
    )
    assert auth.clear_cookie_args(secure=False) == quoin_auth.clear_cookie_args(
        httponly=True, secure=False, samesite="lax", path="/"
    )
    assert auth.cookie_secure_for(False, " HTTPS ") is True
    # No local primitive implementation survives in the auth module.
    auth_source = inspect.getsource(auth)
    assert "import hmac" not in auth_source
    assert "import hashlib" not in auth_source
    assert "compare_digest" not in auth_source
    assert "sha256" not in auth_source
    assert "from quoin_auth import" in auth_source
    # The setup-token machine (lock, mint, fingerprint budget, latch) is the package's.
    setup_source = inspect.getsource(SetupAuthState)
    assert "InMemorySetupToken" in setup_source
    assert "constant_time_equals" in setup_source
    assert "Lock(" not in setup_source
    assert "compare_digest" not in setup_source
    assert "token_urlsafe" not in setup_source
    assert "sha256" not in setup_source
    assert setup_service.SETUP_TOKEN_MAX_FAILED_ATTEMPTS == quoin_auth.MAX_SETUP_ATTEMPTS


def test_editor_sessions_compare_capability_tokens_with_the_shared_primitive() -> None:
    source = inspect.getsource(edit_sessions)
    assert "from quoin_auth import constant_time_equals" in source
    assert "constant_time_equals(session.token, token)" in source
    assert "compare_digest" not in source
