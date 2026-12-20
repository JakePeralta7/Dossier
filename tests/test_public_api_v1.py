"""Public /api/v1 contract: allowlist, security, JSON-only and freshness.

The contract is generated from the app schema (never hand-written); this suite
pins that the committed artifact is fresh, that only allowlisted operations
appear, and that the additive surface is reachable with the same Bearer gate as
the legacy routes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from httpx import AsyncClient

from app.api.public_v1 import PUBLIC_OPERATION_IDS, PUBLIC_OPERATIONS, V1_PREFIX
from app.core.auth_tokens import is_editor_capability_path, is_token_forbidden_path
from app.models.auth import AuthUser
from app.repositories.auth import AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.auth_tokens import AuthTokenService

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "api" / "public-v1.openapi.json"


def _contract_tool():
    spec = importlib.util.spec_from_file_location(
        "export_public_api", ROOT / "tools" / "export_public_api.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_security_classification_matches_the_gate() -> None:
    from app.api.openapi import security_for

    assert security_for("/health") == []
    assert security_for("/api/auth/session") == []
    assert security_for("/api/auth/oidc/login") == []
    assert security_for("/api/setup/status") == []
    assert security_for("/api/settings") == [{"cookieAuth": []}]
    assert security_for("/api/auth/tokens") == [{"cookieAuth": []}]
    assert security_for("/api/auth/logout") == [{"cookieAuth": []}]
    assert security_for("/api/shows") == [{"bearerAuth": []}, {"cookieAuth": []}]
    assert security_for("/api/v1/shows") == [{"bearerAuth": []}, {"cookieAuth": []}]


def test_committed_public_contract_is_fresh() -> None:
    assert OUTPUT.is_file(), "run tools/export_public_api.py"
    assert _contract_tool().render_contract() == OUTPUT.read_text(encoding="utf-8")


def test_allowlist_has_unique_ids_and_no_forbidden_families() -> None:
    ids = [operation.operation_id for operation in PUBLIC_OPERATIONS]
    assert len(ids) == len(set(ids))
    assert set(ids) == PUBLIC_OPERATION_IDS
    for operation in PUBLIC_OPERATIONS:
        assert not is_token_forbidden_path(operation.source_path), operation
        assert operation.source_path.startswith("/api/"), operation


def test_allowlist_excludes_editor_capability_and_captions_paths() -> None:
    for operation in PUBLIC_OPERATIONS:
        assert not is_editor_capability_path(operation.source_path), operation
        assert "captions" not in operation.source_path, operation


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/settings",
        "/api/v1/auth/tokens",
        "/api/v1/episodes/0193f000-0000-7000-8000-000000000001/edit/session",
        "/api/v1/episodes/0193f000-0000-7000-8000-000000000001/edit/project",
        "/api/v1/episodes/0193f000-0000-7000-8000-000000000001/captions.srt",
    ],
)
def test_contract_validator_rejects_excluded_families(path: str) -> None:
    contract = {"paths": {path: {"get": {"operationId": "not_allowed"}}}}

    with pytest.raises(SystemExit):
        _contract_tool()._validate(contract)


def test_v1_routes_exist_in_the_app_schema() -> None:
    from app.main import app

    schema = app.openapi()
    for operation in PUBLIC_OPERATIONS:
        v1_path = V1_PREFIX + operation.source_path[len("/api") :]
        assert v1_path in schema["paths"], v1_path
        assert operation.method.lower() in schema["paths"][v1_path], v1_path


def test_v1_operations_require_bearer_and_only_return_json() -> None:
    from app.main import app

    schema = app.openapi()
    for path, item in schema["paths"].items():
        if not path.startswith(V1_PREFIX + "/"):
            continue
        for method, operation in item.items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            security = operation.get("security") or []
            assert {"bearerAuth"} <= {scheme for req in security for scheme in req}, path
            for status, response in operation["responses"].items():
                if str(status).startswith("2"):
                    assert set((response or {}).get("content") or {}) <= {"application/json"}, (
                        path,
                        status,
                    )


async def test_bearer_scopes_apply_to_the_v1_surface(client: AsyncClient, uow: UnitOfWork) -> None:
    from tests.test_api_auth_tokens import _configure_oidc

    await _configure_oidc(uow)
    user = await uow.repo(AuthUserRepository).add(
        AuthUser(oidc_issuer="https://issuer.example.test", oidc_subject="v1")
    )
    service = AuthTokenService(uow)
    read_token = (
        await service.create(user_id=user.id, name="read", scopes=["read"], expires_at=None)
    ).token
    write_token = (
        await service.create(user_id=user.id, name="write", scopes=["write"], expires_at=None)
    ).token

    assert (
        await client.get("/api/v1/shows", headers={"Authorization": f"Bearer {read_token}"})
    ).status_code == 200
    denied = await client.post(
        "/api/v1/shows",
        json={"name": "v1"},
        headers={"Authorization": f"Bearer {read_token}"},
    )
    assert denied.status_code == 403
    assert denied.json()["code"] == "insufficient_scope"
    created = await client.post(
        "/api/v1/shows",
        json={"name": "v1"},
        headers={"Authorization": f"Bearer {write_token}"},
    )
    assert created.status_code == 201, created.text
