"""XAPP-06 conformance ratchets for Dossier auth cookies and CSRF compare.

Dossier keeps its per-app CSRF model: the token is a random value bound to a
server-side session row and compared in constant time by the gate
middleware (session expiry -- idle 12 h, absolute 7 d -- is the token's
expiry). What is pinned here is the part that can drift: every auth-cookie
write must go through the shared attribute helper, one module owns those
writes, and the CSRF header check must stay on the constant-time helper.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from app.core import auth

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"

INLINE_COOKIE_ATTRIBUTES = frozenset(
    {"httponly", "samesite", "max_age", "path", "secure", "domain", "expires"}
)


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _auth_cookie_writes() -> list[tuple[str, ast.Call]]:
    calls: list[tuple[str, ast.Call]] = []
    for path in sorted(APP.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "set_cookie" and _mentions_auth_cookie(node):
                calls.append((relative, node))
    return calls


def _mentions_auth_cookie(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in {"SESSION_COOKIE", "OIDC_STATE_COOKIE"}:
            return True
        if isinstance(child, ast.Attribute) and child.attr in {
            "SESSION_COOKIE",
            "OIDC_STATE_COOKIE",
        }:
            return True
    return False


def test_auth_cookie_writes_use_the_shared_attribute_helper() -> None:
    writes = _auth_cookie_writes()
    assert writes, "expected at least one auth cookie write"
    for path, call in writes:
        inline = sorted(
            keyword.arg for keyword in call.keywords if keyword.arg in INLINE_COOKIE_ATTRIBUTES
        )
        assert not inline, f"{path} sets cookie attributes inline: {inline}"
        assert any(keyword.arg is None for keyword in call.keywords), (
            f"{path} must expand cookie_args(...)/clear_cookie_args(...)"
        )


def test_auth_cookie_writes_have_one_owner() -> None:
    assert {path for path, _call in _auth_cookie_writes()} == {"app/api/auth.py"}


def test_csrf_header_check_stays_constant_time() -> None:
    middleware = (APP / "api" / "middleware.py").read_text(encoding="utf-8")
    assert "constant_time_equals(header, resolved.csrf_token)" in middleware
    helper = inspect.getsource(auth.constant_time_equals)
    assert "compare_digest" in helper
    assert auth.constant_time_equals("tökén", "tökén") is True
    assert auth.constant_time_equals("tökén", "token") is False
