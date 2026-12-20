"""Excluded route families are unreachable, decoded or encoded.

The MCP has no raw-path escape hatch: every call is an operation id from the
table. These tests prove the table contains no excluded family and that a
forbidden concrete path (in any encoding the server would decode) resolves to
no operation at all.
"""

from __future__ import annotations

import pytest
from dossier_client.paths import is_token_forbidden_path

from dossier_mcp import operations

FORBIDDEN = [
    ("GET", "/api/v1/settings"),
    ("PUT", "/api/v1/settings"),
    ("POST", "/api/v1/setup/complete"),
    ("GET", "/api/v1/setup/status"),
    ("GET", "/api/v1/auth/session"),
    ("POST", "/api/v1/auth/tokens"),
    ("DELETE", "/api/v1/auth/tokens/abc"),
    ("GET", "/api/v1/auth/oidc/login"),
    ("POST", "/api/v1/auth/logout"),
    ("POST", "/api/v1/episodes/abc/edit/session"),
    ("GET", "/api/v1/episodes/abc/edit/project"),
    ("PUT", "/api/v1/episodes/abc/edit/project"),
    ("GET", "/api/v1/episodes/abc/edit/bundle"),
    ("GET", "/api/v1/episodes/abc/media"),
    ("GET", "/api/v1/episodes/abc/thumbnail"),
    ("GET", "/api/v1/episodes/abc/captions.srt"),
    ("GET", "/api/v1/resources/abc/file"),
]

ENCODED = [
    "/api/v1/%73ettings",
    "/api/v1/%2573ettings",
    "/api/v1/%61uth/tokens",
    "/api/v1/%61uth/oidc/login",
    "/api/v1/episodes/abc/%65dit/session",
    "/api/v1/episodes/abc/edit%2Fsession",
    "/api/v1/episodes/abc/%65dit%2Fproject",
    "/api/v1/episodes/abc/%6Dedia",
]


@pytest.mark.parametrize(("method", "path"), FORBIDDEN)
def test_forbidden_paths_resolve_to_no_operation(method: str, path: str) -> None:
    assert operations.resolve(method, path) is None
    assert operations.is_excluded_path(path)


@pytest.mark.parametrize("path", ENCODED)
def test_encoded_forbidden_paths_are_recognized(path: str) -> None:
    assert operations.is_excluded_path(path)
    assert operations.resolve("GET", path) is None


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/settings",
        "/api/v1/auth/tokens",
        "/api/v1/episodes/abc/edit/session",
        "/api/v1/%73ettings",
        "/api/v1/episodes/abc/%65dit/session",
    ],
)
def test_client_path_policy_agrees_on_forbidden_families(path: str) -> None:
    assert is_token_forbidden_path(path)


def test_multipart_create_path_resolves_to_no_operation() -> None:
    # Multipart uploads are not representable in the JSON operation table (the
    # public contract has no multipart request bodies), so the path maps to no
    # operation even though the family is not a token-forbidden path.
    assert operations.resolve("POST", "/api/v1/shows/abc/resources") is None


def test_exposed_paths_still_resolve() -> None:
    revealed = operations.resolve("GET", "/api/v1/shows")
    assert revealed is not None and revealed.id == "shows_list"
    episode = "11111111-1111-1111-1111-111111111111"
    detail = operations.resolve("GET", f"/api/v1/episodes/{episode}")
    assert detail is not None and detail.id == "episodes_get"


def test_no_exposed_operation_path_is_an_excluded_family() -> None:
    for operation in operations.MCP_OPERATIONS:
        assert not operations.is_excluded_path("/api/v1" + operation.path), operation.id


def test_no_exposed_operation_path_has_editor_or_media_segments() -> None:
    for operation in operations.MCP_OPERATIONS:
        segments = set(operation.path.split("/"))
        assert "edit" not in segments, operation.id
        assert "media" not in segments, operation.id
