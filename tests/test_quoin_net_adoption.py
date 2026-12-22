"""EAB-45 ratchet: Dossier consumes the exact-pinned shared request-trust package.

The Host-header syntax predicate behind the SPA CSP ``connect-src`` used to be
a local regex in ``app.main``; it now comes from ``quoin_net``. This pins the
exact version, the package symbol and the predicate's behavior against the
former regex, so an unpinned bump or a local reimplementation fails here.
"""

from __future__ import annotations

import inspect
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import quoin_net
from quoin_net import host_header_is_safe
from starlette.requests import Request

from app import main

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"

#: The predicate Dossier shipped before adopting quoin-net (verbatim).
_LEGACY_HOST_HEADER = re.compile(r"^[A-Za-z0-9.\-:\[\]]{1,255}$")


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def test_quoin_net_is_exactly_pinned_and_runtime_only() -> None:
    project = _pyproject()["project"]
    runtime = [str(item) for item in project.get("dependencies", [])]
    matching = [item for item in runtime if _dependency_name(item) == "quoin-net"]
    assert matching == ["quoin-net==0.1.0"]
    dev = project["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "quoin-net" for item in dev)


def test_lockfile_pins_the_published_quoin_net_artifact() -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "quoin-net"' in lock
    assert "quoin_net-0.1.0-py3-none-any.whl" in lock
    entry = lock.split('[[package]]\nname = "quoin-net"', 1)[1].split("[[package]]", 1)[0]
    assert 'version = "0.1.0"' in entry
    assert 'source = { registry = "https://pypi.org/simple" }' in entry


def test_host_predicate_is_the_package_object() -> None:
    assert main.host_header_is_safe is quoin_net.host_header_is_safe
    source = inspect.getsource(main)
    assert "from quoin_net import host_header_is_safe" in source
    # No local duplicate of the safe-Host predicate remains.
    assert "_HOST_HEADER" not in source
    assert not re.search(r"^(?:import re|from re import)", source, re.MULTILINE)


# One representative per equivalence class of the former regex: plain host,
# host:port, IPv4, bracketed IPv6, bare IPv6, the 255/256 length boundary, the
# empty value, disallowed punctuation, underscore, a control character and a
# non-numeric port. The full cross-product added no distinct outcome.
@pytest.mark.parametrize(
    "host",
    [
        "example.com",
        "example.com:8000",
        "127.0.0.1",
        "[::1]:8000",
        "2001:db8::1",
        "a" * 255,
        "a" * 256,
        "",
        "evil.example;x",
        "under_score.example",
        "example.com\n",
        "example.com:not-a-port",
    ],
)
def test_safe_host_predicate_matches_the_former_regex(host: str) -> None:
    assert host_header_is_safe(host) == (_LEGACY_HOST_HEADER.fullmatch(host) is not None)


# Character-level edges of the former regex, kept explicit because a future
# quoin-net change could special-case one of them while the class
# representatives above still agree: case, non-ASCII, an unclosed IPv6
# bracket, and the disallowed "/", '"' and space.
@pytest.mark.parametrize(
    ("host", "safe"),
    [
        ("EXAMPLE.com", True),
        ("ex\u00e4mple.com", False),
        ("[::1", True),
        ("evil.example/x", False),
        ('quote"example', False),
        ("two words", False),
    ],
)
def test_safe_host_predicate_keeps_character_level_edges(host: str, safe: bool) -> None:
    assert host_header_is_safe(host) is safe
    assert host_header_is_safe(host) == (_LEGACY_HOST_HEADER.fullmatch(host) is not None)


def test_safe_host_predicate_rejects_missing_host() -> None:
    assert not host_header_is_safe(None)
    assert not _LEGACY_HOST_HEADER.fullmatch("")


def _csp_for(host: str | None) -> str:
    headers = [] if host is None else [(b"host", host.encode("latin-1"))]
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": headers})
    return main._content_security_policy(request)  # noqa: SLF001 - behavior under test


# The security boundary that matters: a safe Host is named in connect-src,
# an unsafe one never is. One representative per class (valid host, host:port,
# IPv6:port, length boundary; over-length, punctuation, underscore, control,
# missing value).
@pytest.mark.parametrize(
    ("host", "named"),
    [
        ("example.com", True),
        ("example.com:8000", True),
        ("[::1]:8000", True),
        ("a" * 255, True),
        ("a" * 256, False),
        ("evil.example;x", False),
        ("under_score.example", False),
        ("example.com\n", False),
        (None, False),
    ],
)
def test_csp_connect_src_names_only_a_safe_host(host: str | None, named: bool) -> None:
    csp = _csp_for(host)
    expected = "'self'" if not named else f"'self' ws://{host} wss://{host}"
    assert f"connect-src {expected};" in csp
    # The rest of the policy is unchanged by the predicate.
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
