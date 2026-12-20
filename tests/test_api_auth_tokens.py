"""API-token HTTP contract: session-only management, Bearer gate, CSRF rules.

Postgres-backed like every API test: the middleware resolves tokens through
the shared request UoW. The matrix pins the security boundaries from the
program contract - uniform 401 with no cookie fallback, 403 for scope and
forbidden path families, CSRF waived only for a token that validated, and a
zero-change pass-through when the OIDC gate is disabled.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient

from app.core.auth import CSRF_HEADER, SESSION_COOKIE, hash_session_token, new_session_token
from app.core.auth_tokens import hash_api_token
from app.models.auth import AuthSession, AuthUser
from app.repositories.auth import AuthSessionRepository, AuthTokenRepository, AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.auth_tokens import AuthTokenService

ISSUER = "https://issuer.example.test"
CLIENT_ID = "dossier-test-client"
REDIRECT_URI = "https://dossier.example.test/api/auth/oidc/callback"
NOW = datetime.now(UTC)


async def _configure_oidc(uow: UnitOfWork, *, enabled: bool = True) -> None:
    """Persist OIDC runtime settings (the request scope reads the store)."""

    from app.services.settings_store import SettingsStoreService

    await SettingsStoreService(uow).update_settings(
        values={
            "oidc_enabled": enabled,
            "oidc_issuer_url": ISSUER,
            "oidc_client_id": CLIENT_ID,
            "oidc_redirect_uri": REDIRECT_URI,
            "oidc_allowed_groups": [],
            "cookie_secure": False,
        },
        secrets=None,
        actor="test",
    )


async def _sign_in(
    uow: UnitOfWork, *, subject: str = "alice", csrf: str = "csrf-test-token"
) -> tuple[AuthUser, AuthSession, str]:
    """Create one user + live session row and return (user, session, raw token)."""

    user = await uow.repo(AuthUserRepository).add(
        AuthUser(
            oidc_issuer=ISSUER,
            oidc_subject=subject,
            email=f"{subject}@example.test",
            name=subject,
            preferred_username=subject,
        )
    )
    raw = new_session_token()
    session = await uow.repo(AuthSessionRepository).create(
        user_id=user.id,
        token_hash=hash_session_token(raw),
        csrf_token=csrf,
        created_at=NOW,
        expires_at=NOW + timedelta(hours=1),
    )
    return user, session, raw


def _session_headers(raw: str, csrf: str | None = None) -> dict[str, str]:
    headers = {"Cookie": f"{SESSION_COOKIE}={raw}"}
    if csrf is not None:
        headers[CSRF_HEADER] = csrf
    return headers


async def _mint(uow: UnitOfWork, user_id: UUID, *, scopes: list[str] | None = None) -> str:
    created = await AuthTokenService(uow).create(
        user_id=user_id, name="test token", scopes=scopes, expires_at=None
    )
    return created.token


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------------ disabled


async def test_token_routes_are_404_when_auth_is_disabled(client: AsyncClient) -> None:
    assert (await client.get("/api/auth/tokens")).status_code == 404
    created = await client.post("/api/auth/tokens", json={"name": "x"})
    assert created.status_code == 404
    assert created.json()["code"] == "oidc_not_configured"
    assert (await client.delete(f"/api/auth/tokens/{uuid4()}")).status_code == 404


async def test_disabled_auth_ignores_a_bearer_header(client: AsyncClient) -> None:
    response = await client.get("/api/shows", headers=_bearer("dos_not-a-real-token"))
    assert response.status_code == 200


# ------------------------------------------------------------- session-only


async def test_session_creates_lists_and_revokes_with_one_time_plaintext(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)
    user, _session, raw = await _sign_in(uow)
    headers = _session_headers(raw, "csrf-test-token")

    created = await client.post(
        "/api/auth/tokens",
        json={"name": "  Laptop  ", "scopes": ["read"]},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["token"].startswith("dos_")
    assert body["name"] == "Laptop"
    assert body["scopes"] == ["read"]
    assert "token_hash" not in body
    assert body["revoked_at"] is None
    assert created.headers["cache-control"] == "no-store"

    listed = await client.get("/api/auth/tokens", headers=headers)
    assert listed.status_code == 200, listed.text
    page = listed.json()
    assert set(page) == {"items", "total", "limit", "offset"}
    assert page["total"] == 1
    assert page["limit"] == 50
    assert page["offset"] == 0
    items = page["items"]
    assert len(items) == 1
    assert items[0]["id"] == body["id"]
    assert "token" not in items[0]
    assert "token_hash" not in items[0]
    assert listed.headers["cache-control"] == "no-store"

    revoked = await client.delete(f"/api/auth/tokens/{body['id']}", headers=headers)
    assert revoked.status_code == 204
    assert revoked.headers["cache-control"] == "no-store"
    after = (await client.get("/api/auth/tokens", headers=headers)).json()["items"]
    assert after[0]["revoked_at"] is not None

    row = await uow.repo(AuthTokenRepository).get(UUID(body["id"]))
    assert row is not None
    assert row.token_hash == hash_api_token(body["token"])
    assert row.user_id == user.id


async def test_session_mutations_require_csrf(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    _user, _session, raw = await _sign_in(uow)

    missing = await client.post(
        "/api/auth/tokens", json={"name": "x"}, headers=_session_headers(raw)
    )
    assert missing.status_code == 403
    assert missing.json()["code"] == "csrf_invalid"

    wrong = await client.post(
        "/api/auth/tokens",
        json={"name": "x"},
        headers=_session_headers(raw, "wrong"),
    )
    assert wrong.status_code == 403


async def test_create_validates_name_scope_and_expiry(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    _user, _session, raw = await _sign_in(uow)
    headers = _session_headers(raw, "csrf-test-token")

    for payload in (
        {"name": "   "},
        {"name": "x", "scopes": ["admin"]},
        {"name": "x", "expires_at": "2020-01-01T00:00:00Z"},
        {"name": "x", "expires_at": "2999-01-01T00:00:00Z"},
        {"name": "x", "expires_at": "2027-01-01T00:00:00"},
        {"name": "x" * 101},
    ):
        response = await client.post("/api/auth/tokens", json=payload, headers=headers)
        assert response.status_code == 422, (payload, response.text)


async def test_revoke_is_scoped_to_the_owner(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    _alice, _session, raw = await _sign_in(uow, subject="alice")
    bob = await uow.repo(AuthUserRepository).add(
        AuthUser(oidc_issuer=ISSUER, oidc_subject="bob", preferred_username="bob")
    )
    bob_token = await _mint(uow, bob.id)

    response = await client.delete(
        f"/api/auth/tokens/{await _token_id(uow, bob_token)}",
        headers=_session_headers(raw, "csrf-test-token"),
    )
    assert response.status_code == 404


async def _token_id(uow: UnitOfWork, raw: str) -> UUID:
    row = await uow.repo(AuthTokenRepository).find_by(token_hash=hash_api_token(raw))
    assert row is not None
    return row.id


# ------------------------------------------------------------------ bearer


async def test_read_token_reads_but_cannot_write(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    user, _session, _raw = await _sign_in(uow)
    read_token = await _mint(uow, user.id, scopes=["read"])

    read_response = await client.get("/api/shows", headers=_bearer(read_token))
    assert read_response.status_code == 200
    # Token-authenticated responses are never cacheable.
    assert read_response.headers["cache-control"] == "no-store"
    denied = await client.post("/api/shows", json={"name": "Nope"}, headers=_bearer(read_token))
    assert denied.status_code == 403
    assert denied.json()["code"] == "insufficient_scope"


async def test_write_token_writes_without_csrf(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    user, _session, _raw = await _sign_in(uow)
    write_token = await _mint(uow, user.id, scopes=["write"])

    created = await client.post(
        "/api/shows", json={"name": "Token show"}, headers=_bearer(write_token)
    )
    assert created.status_code == 201, created.text
    assert (await client.get("/api/shows", headers=_bearer(write_token))).status_code == 200


async def test_token_cannot_reach_management_settings_or_oidc(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)
    user, _session, raw = await _sign_in(uow)
    write_token = await _mint(uow, user.id, scopes=["write"])

    for method, path, kwargs in (
        ("GET", "/api/auth/tokens", {}),
        ("POST", "/api/auth/tokens", {"json": {"name": "x"}}),
        ("GET", "/api/settings", {}),
        ("PUT", "/api/settings", {"json": {"revision": 0, "values": {}}}),
        ("GET", "/api/auth/oidc/login", {}),
        ("POST", "/api/auth/logout", {}),
    ):
        response = await client.request(method, path, headers=_bearer(write_token), **kwargs)
        assert response.status_code == 403, (method, path, response.text)
        assert response.json()["code"] == "scope_forbidden", (method, path)

    # The session probe is allowed and reports the token's user, not CSRF.
    probe = await client.get("/api/auth/session", headers=_bearer(write_token))
    assert probe.status_code == 200
    body = probe.json()
    assert body["authenticated"] is True
    assert body["csrf_token"] is None
    assert body["user"]["preferred_username"] == "alice"

    # A session probe keeps the same documented shape with its CSRF token.
    session_probe = await client.get("/api/auth/session", headers=_session_headers(raw))
    assert session_probe.status_code == 200
    assert session_probe.json()["csrf_token"] == "csrf-test-token"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/episodes/{episode}/edit/session"),
        ("GET", "/api/episodes/{episode}/edit/project"),
        ("PUT", "/api/episodes/{episode}/edit/project"),
        ("GET", "/api/episodes/{episode}/edit/bundle"),
        ("GET", "/api/episodes/{episode}/edit/media/master.mp4"),
        ("POST", "/api/v1/episodes/{episode}/edit/session"),
    ],
)
async def test_write_token_cannot_reach_editor_capability_routes(
    client: AsyncClient, uow: UnitOfWork, method: str, path: str
) -> None:
    await _configure_oidc(uow)
    user, _session, _raw = await _sign_in(uow)
    write_token = await _mint(uow, user.id, scopes=["write"])

    response = await client.request(
        method, path.format(episode=uuid4()), headers=_bearer(write_token)
    )

    assert response.status_code == 403, (method, path, response.text)
    assert response.json()["code"] == "scope_forbidden"


async def test_session_ux_reaches_editor_routes_unchanged(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)
    _user, _session, raw = await _sign_in(uow)
    headers = _session_headers(raw, "csrf-test-token")
    episode = uuid4()

    probe = await client.get("/api/auth/session", headers=headers)
    assert probe.status_code == 200
    assert probe.json()["authenticated"] is True

    # The capability routes are still for the browser editor's session flow:
    # the session reaches the handler (whatever it answers for a missing
    # episode) and is never stopped by the Bearer-token policy.
    for method, path in (
        ("POST", f"/api/episodes/{episode}/edit/session"),
        ("GET", f"/api/episodes/{episode}/edit/project"),
    ):
        response = await client.request(method, path, headers=headers)
        assert response.status_code != 403, (method, path, response.text)
        assert response.json().get("code") != "scope_forbidden", (method, path)


async def test_token_cannot_revoke_a_token(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    user, _session, _raw = await _sign_in(uow)
    write_token = await _mint(uow, user.id, scopes=["write"])
    victim = await _mint(uow, user.id)
    victim_id = await _token_id(uow, victim)

    response = await client.delete(f"/api/auth/tokens/{victim_id}", headers=_bearer(write_token))

    assert response.status_code == 403
    assert response.json()["code"] == "scope_forbidden"
    # Nothing was revoked: the victim token still authenticates.
    assert (await client.get("/api/shows", headers=_bearer(victim))).status_code == 200


async def test_require_session_auth_refuses_token_callers_directly() -> None:
    from types import SimpleNamespace

    from starlette.requests import Request

    from app.api.auth import AuthRouteError
    from app.api.tokens import require_session_auth

    runtime = SimpleNamespace(
        effective=lambda: SimpleNamespace(auth_enabled=True, auth_misconfigured=False)
    )
    request = Request({"type": "http", "headers": []})
    request.state.auth_token = object()
    request.state.auth_session = None

    with pytest.raises(AuthRouteError) as excinfo:
        await require_session_auth(request, runtime)  # type: ignore[arg-type]

    assert excinfo.value.status_code == 403
    assert excinfo.value.code == "scope_forbidden"

    session = object()
    request.state.auth_token = None
    request.state.auth_session = session
    assert await require_session_auth(request, runtime) is session  # type: ignore[arg-type]


async def test_plaintext_token_never_appears_in_logs(
    client: AsyncClient, uow: UnitOfWork, caplog: pytest.LogCaptureFixture
) -> None:
    await _configure_oidc(uow)
    _user, _session, raw = await _sign_in(uow)
    headers = _session_headers(raw, "csrf-test-token")

    with caplog.at_level(logging.INFO):
        created = await client.post("/api/auth/tokens", json={"name": "log-check"}, headers=headers)
        body = created.json()
        revoked = await client.delete(f"/api/auth/tokens/{body['id']}", headers=headers)

    assert created.status_code == 201
    assert revoked.status_code == 204
    assert body["token"] not in caplog.text
    assert hash_api_token(body["token"]) not in caplog.text


async def test_invalid_expired_and_revoked_tokens_are_uniform_401(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)
    user, _session, raw = await _sign_in(uow)
    service = AuthTokenService(uow)

    live = await service.create(user_id=user.id, name="live", scopes=["read"], expires_at=None)
    revoked = await service.create(
        user_id=user.id, name="revoked", scopes=["read"], expires_at=None
    )
    await service.revoke(user_id=user.id, token_id=revoked.view.id)
    expired = await service.create(
        user_id=user.id,
        name="expired",
        scopes=["read"],
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    row = await uow.repo(AuthTokenRepository).get(expired.view.id)
    assert row is not None
    row.expires_at = datetime.now(UTC) - timedelta(hours=1)
    await uow.session.flush()

    for credential in (
        "dos_not-a-real-token",
        revoked.token,
        expired.token,
        "",
    ):
        header = (
            {"Authorization": f"Bearer {credential}"} if credential else {"Authorization": "Bearer"}
        )
        # A valid session cookie is present: a bad Bearer must never fall back.
        response = await client.get("/api/shows", headers={**_session_headers(raw), **header})
        assert response.status_code == 401, credential
        assert response.json()["code"] == "auth_required"

    assert (await client.get("/api/shows", headers=_bearer(live.token))).status_code == 200


async def test_token_is_never_accepted_from_query_or_cookie(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)
    user, _session, _raw = await _sign_in(uow)
    token = await _mint(uow, user.id)

    assert (await client.get(f"/api/shows?token={token}")).status_code == 401
    assert (
        await client.get("/api/shows", headers={"Cookie": f"{SESSION_COOKIE}={token}"})
    ).status_code == 401


async def test_invalid_bearer_wins_over_missing_csrf(client: AsyncClient, uow: UnitOfWork) -> None:
    await _configure_oidc(uow)
    _user, _session, raw = await _sign_in(uow)

    response = await client.post(
        "/api/shows",
        json={"name": "x"},
        headers={**_session_headers(raw), **_bearer("dos_bogus")},
    )
    assert response.status_code == 401
    assert response.json()["code"] == "auth_required"
