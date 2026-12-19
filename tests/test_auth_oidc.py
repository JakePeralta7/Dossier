"""OIDC auth endpoints, auth gate middleware and backend integration tests.

All provider I/O goes through the ``app.core.oidc`` HTTP client factory seam
(no real network); DB work runs against the disposable Postgres test database
through the shared test UoW override.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from joserfc import jwt as jose_jwt
from joserfc.jwk import RSAKey
from pydantic import SecretStr

from app.api import setup as setup_api
from app.api.auth import _validated_next
from app.config import settings
from app.core import oidc
from app.core.auth import (
    CSRF_HEADER,
    SESSION_COOKIE,
    SESSION_MAX_SECONDS,
    hash_session_token,
)
from app.main import app
from app.repositories.auth import AuthSessionRepository, AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services import setup as setup_service
from app.services.auth import AuthService
from tests.settings_support import apply_settings

ISSUER = "https://issuer.example.test"
CLIENT_ID = "dossier-client"
CLIENT_SECRET = "client-secret-sentinel-xyz"
REDIRECT_URI = "https://app.example.test/api/auth/oidc/callback"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
TOKEN_URL = f"{ISSUER}/token"
JWKS_URL = f"{ISSUER}/jwks"
USERINFO_URL = f"{ISSUER}/userinfo"

PROFILE = {
    "email": "alice@example.test",
    "name": "Alice Example",
    "preferred_username": "alice",
}


def _discovery_metadata(**overrides: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "issuer": ISSUER,
        "authorization_endpoint": f"{ISSUER}/authorize",
        "token_endpoint": TOKEN_URL,
        "jwks_uri": JWKS_URL,
        "userinfo_endpoint": USERINFO_URL,
        "id_token_signing_alg_values_supported": ["RS256"],
    }
    metadata.update(overrides)
    return metadata


@pytest.fixture(scope="session")
def rsa_key() -> RSAKey:
    return RSAKey.generate_key(2048)


@pytest.fixture(scope="session")
def jwks(rsa_key: RSAKey) -> dict[str, Any]:
    public = rsa_key.as_dict(private=False)
    public.update({"kid": "test-key", "use": "sig", "alg": "RS256"})
    return {"keys": [public]}


def _id_token(
    rsa_key: RSAKey,
    *,
    nonce: str,
    sub: str = "user-123",
    extra: dict[str, Any] | None = None,
) -> str:
    claims: dict[str, Any] = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "exp": int(time.time()) + 300,
        "iat": int(time.time()) - 10,
        "sub": sub,
        "nonce": nonce,
    }
    if extra:
        claims.update(extra)
    return jose_jwt.encode(
        {"alg": "RS256", "kid": "test-key", "typ": "JWT"},
        claims,
        rsa_key,
    )


def _http_status_error(url: str = ISSUER, status: int = 500) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", url)
    return httpx.HTTPStatusError(
        "provider boom",
        request=request,
        response=httpx.Response(status, request=request),
    )


class FakeResponse:
    def __init__(
        self,
        payload: Any = None,
        *,
        status_error: Exception | None = None,
        json_error: Exception | None = None,
    ) -> None:
        self.payload = payload
        self.status_error = status_error
        self.json_error = json_error

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    def json(self) -> Any:
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeHttp:
    """In-memory provider responses behind Authlib's httpx transport seam."""

    def __init__(self, jwks_doc: dict[str, Any]) -> None:
        self.get_responses: dict[str, FakeResponse] = {
            DISCOVERY_URL: FakeResponse(_discovery_metadata()),
            JWKS_URL: FakeResponse(jwks_doc),
            USERINFO_URL: FakeResponse({"sub": "user-123"}),
        }
        self.post_responses: dict[str, FakeResponse] = {
            TOKEN_URL: FakeResponse({"id_token": "", "access_token": "access-token"})
        }
        self.get_calls: list[tuple[str, dict[str, str]]] = []
        self.post_calls: list[tuple[str, dict[str, Any] | None]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        data = dict(parse_qsl(request.content.decode("utf-8"))) if request.content else None
        if request.method == "GET":
            url = str(request.url)
            self.get_calls.append((url, dict(request.headers)))
            fake = self.get_responses.get(url, FakeResponse({}))
        else:
            url = str(request.url)
            self.post_calls.append((url, data))
            fake = self.post_responses.get(url, FakeResponse({}))
        if fake.status_error is not None:
            raise fake.status_error
        content = b"not json" if fake.json_error else json.dumps(fake.payload).encode()
        return httpx.Response(
            200,
            content=content,
            headers={"content-type": "application/json"},
        )


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch, jwks: dict[str, Any]) -> FakeHttp:
    fake = FakeHttp(jwks)
    monkeypatch.setattr(oidc, "_make_transport", lambda: httpx.MockTransport(fake.handle))
    return fake


async def _configure_oidc(
    uow: UnitOfWork,
    *,
    enabled: bool = True,
    issuer: str = ISSUER,
    client_id: str = CLIENT_ID,
    redirect_uri: str = REDIRECT_URI,
    secret: str | None = CLIENT_SECRET,
    allowed_groups: list[str] | None = None,
    cookie_secure: bool = False,
) -> None:
    """Persist the OIDC runtime settings: request scope reads the store."""

    from app.services.settings_store import SettingsStoreService

    await SettingsStoreService(uow).update_settings(
        values={
            "oidc_enabled": enabled,
            "oidc_issuer_url": issuer,
            "oidc_client_id": client_id,
            "oidc_redirect_uri": redirect_uri,
            "oidc_allowed_groups": allowed_groups or [],
            "cookie_secure": cookie_secure,
        },
        secrets={"oidc_client_secret": secret} if secret is not None else None,
        actor="test",
    )


@pytest.fixture
async def configured_oidc(uow: UnitOfWork) -> None:
    await _configure_oidc(uow)


def _assert_error(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert body["code"] == code
    assert isinstance(body["detail"], str) and body["detail"]
    return body


def _set_cookie_headers(response: httpx.Response, name: str) -> list[str]:
    return [
        header
        for header in response.headers.get_list("set-cookie")
        if header.lower().startswith(f"{name.lower()}=")
    ]


def _cookie_attributes(header: str) -> dict[str, str]:
    parts = [part.strip() for part in header.split(";")]
    attributes: dict[str, str] = {}
    for part in parts[1:]:
        key, _, value = part.partition("=")
        attributes[key.strip().lower()] = value.strip()
    return attributes


def _assert_state_cookie_cleared(response: httpx.Response) -> None:
    headers = _set_cookie_headers(response, oidc.OIDC_STATE_COOKIE)
    assert headers, response.headers.get_list("set-cookie")
    assert any(
        _cookie_attributes(header).get("max-age") == "0"
        and _cookie_attributes(header).get("path") == "/"
        for header in headers
    )


async def _begin_login(
    client: AsyncClient,
    *,
    next_path: str | None = None,
) -> tuple[httpx.Response, dict[str, Any]]:
    url = "/api/auth/oidc/login"
    if next_path is not None:
        url += f"?next={next_path}"
    response = await client.get(url)
    assert response.status_code == 302, response.text
    raw_cookie = client.cookies.get(oidc.OIDC_STATE_COOKIE)
    assert raw_cookie
    key = oidc.state_cookie_key(settings.config_dir)
    payload = oidc.decode_state_cookie(raw_cookie, key, now=time.time())
    assert payload is not None
    return response, payload


async def _complete_login(
    client: AsyncClient,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
    *,
    next_path: str | None = None,
    sub: str = "user-123",
    id_token_extra: dict[str, Any] | None = None,
    userinfo: dict[str, Any] | None = None,
    omit_userinfo: bool = False,
) -> tuple[httpx.Response, dict[str, Any]]:
    _login_response, payload = await _begin_login(client, next_path=next_path)
    token = _id_token(
        rsa_key,
        nonce=str(payload["nonce"]),
        sub=sub,
        extra=id_token_extra,
    )
    fake_http.post_responses[TOKEN_URL] = FakeResponse(
        {"id_token": token, "access_token": "access-token-1"}
    )
    if omit_userinfo:
        fake_http.get_responses[USERINFO_URL] = FakeResponse(
            status_error=_http_status_error(USERINFO_URL)
        )
    else:
        fake_http.get_responses[USERINFO_URL] = FakeResponse(
            userinfo if userinfo is not None else {"sub": sub, **PROFILE}
        )
    callback = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "auth-code-1", "state": payload["state"]},
    )
    return callback, payload


async def _login_session(
    client: AsyncClient,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
    *,
    sub: str = "user-123",
    id_token_extra: dict[str, Any] | None = None,
    userinfo: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    callback, _payload = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub=sub,
        id_token_extra=id_token_extra,
        userinfo=userinfo,
    )
    assert callback.status_code == 302, callback.text
    raw_token = client.cookies.get(SESSION_COOKIE)
    assert raw_token
    session_response = await client.get("/api/auth/session")
    assert session_response.status_code == 200
    body = session_response.json()
    assert body["authenticated"] is True
    csrf = body["csrf_token"]
    assert isinstance(csrf, str) and csrf
    return raw_token, csrf, body


async def _session_counts(uow: UnitOfWork) -> tuple[int, int]:
    users = await uow.repo(AuthUserRepository).count()
    sessions = await uow.repo(AuthSessionRepository).count()
    return users, sessions


# ------------------------------------------------------------------ disabled


async def test_disabled_mode_zero_behavior_change(client: AsyncClient, uow: UnitOfWork) -> None:
    assert settings.auth_enabled is False

    probe = await client.get("/api/auth/session")
    assert probe.status_code == 200
    assert probe.json() == {
        "auth_enabled": False,
        "authenticated": False,
        "user": None,
        "csrf_token": None,
    }
    assert "set-cookie" not in probe.headers

    shows = await client.get("/api/shows")
    assert shows.status_code == 200
    assert "set-cookie" not in shows.headers
    assert "x-csrf" not in {key.lower() for key in shows.headers}

    created = await client.post("/api/shows", json={"name": "No Auth Show"})
    assert created.status_code == 201, created.text
    assert "set-cookie" not in created.headers
    assert await _session_counts(uow) == (0, 0)


# -------------------------------------------------------------- misconfigured


async def test_misconfigured_fails_closed_but_session_probe_works(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow, issuer="", client_id="", redirect_uri="")

    protected = await client.get("/api/shows")
    _assert_error(protected, 503, "auth_misconfigured")
    assert protected.headers["cache-control"] == "no-store"
    assert protected.headers["x-content-type-options"] == "nosniff"
    assert protected.headers["x-request-id"]

    probe = await client.get("/api/auth/session")
    assert probe.status_code == 200
    assert probe.json() == {
        "auth_enabled": True,
        "authenticated": False,
        "user": None,
        "csrf_token": None,
    }

    login = await client.get("/api/auth/oidc/login")
    _assert_error(login, 503, "auth_misconfigured")

    callback = await client.get("/api/auth/oidc/callback", params={"code": "c"})
    _assert_error(callback, 503, "auth_misconfigured")
    _assert_state_cookie_cleared(callback)


def test_misconfigured_startup_warning_names_only_missing_settings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    apply_settings(monkeypatch, oidc_enabled=True)
    apply_settings(monkeypatch, oidc_issuer_url="")
    apply_settings(monkeypatch, oidc_client_id="configured-client")
    apply_settings(monkeypatch, oidc_redirect_uri="")
    apply_settings(monkeypatch, oidc_client_secret=SecretStr(CLIENT_SECRET))

    from app.main import _log_auth_configuration

    auth_logger = logging.getLogger("dossier.api")
    was_disabled = auth_logger.disabled
    auth_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.api"):
            _log_auth_configuration()
    finally:
        auth_logger.disabled = was_disabled

    warning = " ".join(record.getMessage() for record in caplog.records)
    assert "oidc_issuer_url" in warning
    assert "oidc_redirect_uri" in warning
    assert "configured-client" not in warning
    assert CLIENT_SECRET not in warning


# --------------------------------------------------------- enabled + configured


async def test_enabled_gate_protects_api_and_allows_public_paths(
    client: AsyncClient, configured_oidc: None, fake_http: FakeHttp
) -> None:
    protected = await client.get("/api/shows", headers={"X-Request-ID": "corr-auth"})
    _assert_error(protected, 401, "auth_required")
    assert protected.headers["cache-control"] == "no-store"
    assert protected.headers["x-content-type-options"] == "nosniff"
    assert protected.headers["referrer-policy"] == "no-referrer"
    assert protected.headers["x-request-id"] == "corr-auth"

    health = await client.get("/health")
    assert health.status_code == 200
    ready = await client.get("/readyz")
    assert ready.status_code != 401
    assert ready.json().get("code") != "auth_required"
    root = await client.get("/")
    assert root.status_code in {200, 307}
    setup_nonexistent = await client.get("/api/setup/probe")
    assert setup_nonexistent.status_code == 404
    assert setup_nonexistent.json()["code"] != "auth_required"

    session = await client.get("/api/auth/session")
    assert session.status_code == 200
    assert session.json() == {
        "auth_enabled": True,
        "authenticated": False,
        "user": None,
        "csrf_token": None,
    }

    login = await client.get("/api/auth/oidc/login")
    assert login.status_code == 302
    assert login.headers["location"].startswith(f"{ISSUER}/authorize?")

    callback = await client.get("/api/auth/oidc/callback")
    _assert_error(callback, 400, "oidc_invalid_state")
    _assert_state_cookie_cleared(callback)

    # Public auth routes remain reachable when auth is disabled too (404 codes).
    assert fake_http is not None


async def test_disabled_auth_login_is_404_not_configured(client: AsyncClient) -> None:
    login = await client.get("/api/auth/oidc/login")
    _assert_error(login, 404, "oidc_not_configured")
    callback = await client.get("/api/auth/oidc/callback")
    _assert_error(callback, 404, "oidc_not_configured")
    _assert_state_cookie_cleared(callback)


async def test_setup_wizard_usable_pre_setup_then_gate_enforced_post_setup(
    client: AsyncClient,
    uow: UnitOfWork,
    configured_oidc: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from sqlalchemy import text

    monkeypatch.setattr(settings, "config_dir", tmp_path)
    await _configure_oidc(uow, issuer="", client_id="", redirect_uri="")
    # Setup state lives in PostgreSQL; clear the completion marker in the
    # shared test transaction so the wizard/gate flow starts pre-setup.
    await uow.session.execute(
        text("UPDATE settings_state SET setup_completed_at = NULL WHERE id = 1")
    )
    await uow.session.flush()
    # Complete in configured state later by restoring fields, but pre-setup
    # the setup gate must win before the auth gate (503 setup_required, not auth).
    setup_api.reset_setup_token_attempts()
    setup_service.reset_setup_token_state()
    setup_service.reset_model_download_state()

    async def no_download(_config: object = None) -> None:
        return None

    monkeypatch.setattr(setup_service, "_run_model_download", no_download)
    assert client  # keep the shared test UoW override installed
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as setup_client:
            status = await setup_client.get("/setup/status")
            assert status.status_code == 200, status.text
            pre = await setup_client.get("/api/shows")
            assert pre.status_code == 503
            assert pre.json()["code"] == "setup_required"

            token = setup_service.ensure_token_when_incomplete(settings)
            assert token
            complete = await setup_client.post(
                "/setup/complete",
                json={
                    "s3_endpoint_url": "https://s3.example.test:9000",
                    "s3_bucket": "media-bucket",
                    "s3_region": "us-east-1",
                    "s3_addressing_style": "path",
                    "s3_access_key": "access-key",
                    "s3_secret_key": "secret-key",
                    "force": True,
                },
                headers={"X-Setup-Token": token},
            )
            assert complete.status_code == 200, complete.text

            await _configure_oidc(uow)

            assert (await setup_client.get("/setup/status")).status_code == 404
            gated = await setup_client.get("/api/shows")
            _assert_error(gated, 401, "auth_required")
            probe = await setup_client.get("/api/auth/session")
            assert probe.status_code == 200
            assert probe.json()["auth_enabled"] is True
            assert probe.json()["authenticated"] is False
            assert (await setup_client.get("/")).status_code in {200, 307}
    finally:
        setup_service.reset_model_download_state()
        setup_service.reset_setup_token_state()
        setup_api.reset_setup_token_attempts()


async def test_login_happy_path_cookies_session_probe_and_protected_routes(
    client: AsyncClient,
    uow: UnitOfWork,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    login_response, payload = await _begin_login(client, next_path="/shows/1%3Ftab%3Dcast")
    location = login_response.headers["location"]
    parts = urlsplit(location)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{ISSUER}/authorize"
    query = parse_qs(parts.query)
    assert query["client_id"] == [CLIENT_ID]
    assert query["response_type"] == ["code"]
    assert query["redirect_uri"] == [REDIRECT_URI]
    assert query["scope"] == ["openid profile email"]
    assert query["state"] == [payload["state"]]
    assert query["nonce"] == [payload["nonce"]]
    assert query["code_challenge_method"] == ["S256"]
    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(str(payload["verifier"]).encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert query["code_challenge"] == [expected_challenge]
    assert payload["next"] == "/shows/1?tab=cast"
    assert "code_verifier" not in query

    state_headers = _set_cookie_headers(login_response, oidc.OIDC_STATE_COOKIE)
    assert len(state_headers) == 1
    state_attrs = _cookie_attributes(state_headers[0])
    assert state_attrs["path"] == "/"
    assert state_attrs["max-age"] == str(oidc.STATE_MAX_AGE_SECONDS)
    assert "httponly" in state_attrs
    assert state_attrs["samesite"].lower() == "lax"
    assert "secure" not in state_attrs

    token = _id_token(rsa_key, nonce=str(payload["nonce"]), extra={"email": "alice@example.test"})
    fake_http.post_responses[TOKEN_URL] = FakeResponse(
        {"id_token": token, "access_token": "access-token-1"}
    )
    fake_http.get_responses[USERINFO_URL] = FakeResponse(
        {
            "sub": "user-123",
            "name": "Alice Example",
            "preferred_username": "alice",
        }
    )

    callback = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "auth-code-1", "state": payload["state"]},
    )
    assert callback.status_code == 302, callback.text
    assert callback.headers["location"] == "/shows/1?tab=cast"
    _assert_state_cookie_cleared(callback)
    session_headers = _set_cookie_headers(callback, SESSION_COOKIE)
    assert len(session_headers) == 1
    session_attrs = _cookie_attributes(session_headers[0])
    assert session_attrs["path"] == "/"
    assert session_attrs["max-age"] == str(SESSION_MAX_SECONDS)
    assert "httponly" in session_attrs
    assert session_attrs["samesite"].lower() == "lax"
    assert "secure" not in session_attrs

    raw_token = client.cookies.get(SESSION_COOKIE)
    assert raw_token
    assert raw_token != ""
    assert hash_session_token(raw_token) != raw_token
    row = await uow.repo(AuthSessionRepository).get(hash_session_token(raw_token))
    assert row is not None
    assert CLIENT_SECRET not in callback.text
    assert token not in callback.text

    probe = await client.get("/api/auth/session")
    assert probe.status_code == 200
    probe_body = probe.json()
    assert probe_body == {
        "auth_enabled": True,
        "authenticated": True,
        "user": {
            "email": "alice@example.test",
            "name": "Alice Example",
            "preferred_username": "alice",
        },
        "csrf_token": row.csrf_token,
    }

    protected = await client.get("/api/shows")
    assert protected.status_code == 200

    missing = await client.post("/api/shows", json={"name": "CSRF Missing"})
    _assert_error(missing, 403, "csrf_invalid")
    wrong = await client.post(
        "/api/shows",
        json={"name": "CSRF Wrong"},
        headers={CSRF_HEADER: "wrong-token"},
    )
    _assert_error(wrong, 403, "csrf_invalid")
    non_ascii = await client.post(
        "/api/shows",
        json={"name": "CSRF Unicode"},
        headers={CSRF_HEADER: "tökén-ü".encode("latin-1")},  # type: ignore[dict-item]
    )
    _assert_error(non_ascii, 403, "csrf_invalid")
    users, sessions = await _session_counts(uow)
    assert (users, sessions) == (1, 1)

    created = await client.post(
        "/api/shows",
        json={"name": "CSRF Valid"},
        headers={CSRF_HEADER: row.csrf_token},
    )
    assert created.status_code == 201, created.text
    assert created.json()["name"] == "CSRF Valid"

    logout_missing = await client.post("/api/auth/logout")
    _assert_error(logout_missing, 403, "csrf_invalid")
    logout = await client.post("/api/auth/logout", headers={CSRF_HEADER: row.csrf_token})
    assert logout.status_code == 204
    cleared = _set_cookie_headers(logout, SESSION_COOKIE)
    assert cleared and _cookie_attributes(cleared[0]).get("max-age") == "0"
    assert await uow.repo(AuthSessionRepository).get(hash_session_token(raw_token)) is None

    stale = await client.get("/api/shows", headers={"Cookie": f"{SESSION_COOKIE}={raw_token}"})
    _assert_error(stale, 401, "auth_required")


async def test_logout_requires_authentication(client: AsyncClient, configured_oidc: None) -> None:
    response = await client.post("/api/auth/logout")
    _assert_error(response, 401, "auth_required")


async def test_expired_and_tampered_session_cookie_are_401(
    client: AsyncClient,
    uow: UnitOfWork,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    raw_token, _csrf, _body = await _login_session(client, fake_http, rsa_key)

    tampered = await client.get(
        "/api/shows",
        headers={"Cookie": f"{SESSION_COOKIE}={raw_token}tampered"},
    )
    _assert_error(tampered, 401, "auth_required")

    client.cookies.clear()
    record = await uow.repo(AuthSessionRepository).get(hash_session_token(raw_token))
    assert record is not None
    record.expires_at = record.created_at.replace(year=2000)
    await uow.session.flush()

    expired = await client.get("/api/shows", headers={"Cookie": f"{SESSION_COOKIE}={raw_token}"})
    _assert_error(expired, 401, "auth_required")
    probe = await client.get(
        "/api/auth/session", headers={"Cookie": f"{SESSION_COOKIE}={raw_token}"}
    )
    assert probe.status_code == 200
    assert probe.json()["authenticated"] is False


async def test_allowed_groups_allow_and_deny_from_id_token_only(
    client: AsyncClient,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    await _configure_oidc(uow, allowed_groups=["admins"])

    denied, _ = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub="user-denied",
        id_token_extra={"groups": ["users"]},
    )
    _assert_error(denied, 403, "oidc_group_denied")
    _assert_state_cookie_cleared(denied)
    assert not _set_cookie_headers(denied, SESSION_COOKIE)
    # Gate runs before userinfo merge: no userinfo request on denial.
    assert all(url != USERINFO_URL for url, _headers in fake_http.get_calls)
    assert await _session_counts(uow) == (0, 0)

    client.cookies.clear()
    fake_http.get_calls.clear()
    denied_userinfo, _ = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub="user-userinfo-only",
        id_token_extra={},
        userinfo={"sub": "user-userinfo-only", "groups": ["admins"]},
    )
    _assert_error(denied_userinfo, 403, "oidc_group_denied")
    assert all(url != USERINFO_URL for url, _headers in fake_http.get_calls)
    assert await _session_counts(uow) == (0, 0)

    client.cookies.clear()
    allowed, _ = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub="user-admin",
        id_token_extra={"groups": ["admins"]},
        userinfo={"sub": "user-admin", "groups": ["other"], **PROFILE},
    )
    assert allowed.status_code == 302, allowed.text
    assert _set_cookie_headers(allowed, SESSION_COOKIE)
    assert await _session_counts(uow) == (1, 1)


async def test_repeat_login_upserts_same_user_and_creates_new_sessions(
    client: AsyncClient,
    uow: UnitOfWork,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    first_callback, _ = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub="sub-repeat",
        id_token_extra={"email": "first@example.test", "name": "First"},
        userinfo={"sub": "sub-repeat", "preferred_username": "first"},
    )
    assert first_callback.status_code == 302
    users_repo = uow.repo(AuthUserRepository)
    user = await users_repo.find_by_identity(ISSUER, "sub-repeat")
    assert user is not None
    assert user.email == "first@example.test"
    user_id = user.id

    client.cookies.clear()
    second_callback, _ = await _complete_login(
        client,
        fake_http,
        rsa_key,
        sub="sub-repeat",
        id_token_extra={"email": "second@example.test", "name": "Second"},
        userinfo={"sub": "sub-repeat", "preferred_username": "second"},
    )
    assert second_callback.status_code == 302
    await uow.session.refresh(user)
    users, sessions = await _session_counts(uow)
    assert (users, sessions) == (1, 2)
    assert user.id == user_id
    assert user.email == "second@example.test"
    assert user.name == "Second"
    assert user.preferred_username == "second"


# ---------------------------------------------------------- callback failures


async def test_callback_maps_provider_failures_and_clears_state(
    client: AsyncClient,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
    caplog: pytest.LogCaptureFixture,
) -> None:
    auth_logger = logging.getLogger("dossier.auth")
    was_disabled = auth_logger.disabled
    auth_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.auth"):
            # Discovery failure on login -> 502 oidc_discovery_failed.
            original_discovery = fake_http.get_responses[DISCOVERY_URL]
            fake_http.get_responses[DISCOVERY_URL] = FakeResponse(
                status_error=_http_status_error(DISCOVERY_URL)
            )
            login_fail = await client.get("/api/auth/oidc/login")
            _assert_error(login_fail, 502, "oidc_discovery_failed")
            fake_http.get_responses[DISCOVERY_URL] = original_discovery

            # Provider error param -> 400 oidc_invalid_state.
            _login_response, payload = await _begin_login(client)
            raw_state_cookie = client.cookies.get(oidc.OIDC_STATE_COOKIE)
            assert raw_state_cookie
            state_header = {"Cookie": f"{oidc.OIDC_STATE_COOKIE}={raw_state_cookie}"}
            provider_error = await client.get(
                "/api/auth/oidc/callback",
                params={"error": "access_denied", "state": payload["state"]},
            )
            _assert_error(provider_error, 400, "oidc_invalid_state")
            _assert_state_cookie_cleared(provider_error)

            # Discovery failure on callback -> 502 oidc_unavailable.
            fake_http.get_responses[DISCOVERY_URL] = FakeResponse(
                status_error=_http_status_error(DISCOVERY_URL)
            )
            cb_discovery = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_discovery, 502, "oidc_unavailable")
            _assert_state_cookie_cleared(cb_discovery)
            fake_http.get_responses[DISCOVERY_URL] = original_discovery

            # Token exchange failure -> 502 oidc_unavailable.
            fake_http.post_responses[TOKEN_URL] = FakeResponse(
                status_error=_http_status_error(TOKEN_URL, 400)
            )
            cb_token = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_token, 502, "oidc_unavailable")
            _assert_state_cookie_cleared(cb_token)

            # Missing id_token -> 401 oidc_invalid_token.
            fake_http.post_responses[TOKEN_URL] = FakeResponse({"access_token": "at"})
            cb_missing_id = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_missing_id, 401, "oidc_invalid_token")
            _assert_state_cookie_cleared(cb_missing_id)

            # Invalid id_token (wrong nonce) -> 401 oidc_invalid_token.
            bad_token = _id_token(rsa_key, nonce="different-nonce")
            fake_http.post_responses[TOKEN_URL] = FakeResponse(
                {"id_token": bad_token, "access_token": "at"}
            )
            cb_bad_id = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_bad_id, 401, "oidc_invalid_token")
            _assert_state_cookie_cleared(cb_bad_id)

            # JWKS fetch failure -> 502 oidc_unavailable.
            good_token = _id_token(rsa_key, nonce=str(payload["nonce"]))
            fake_http.post_responses[TOKEN_URL] = FakeResponse(
                {"id_token": good_token, "access_token": "at"}
            )
            original_jwks = fake_http.get_responses[JWKS_URL]
            fake_http.get_responses[JWKS_URL] = FakeResponse(
                status_error=_http_status_error(JWKS_URL)
            )
            cb_jwks = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_jwks, 502, "oidc_unavailable")
            _assert_state_cookie_cleared(cb_jwks)
            fake_http.get_responses[JWKS_URL] = original_jwks

            # Userinfo failure (advertised) -> 502 oidc_unavailable.
            fake_http.get_responses[USERINFO_URL] = FakeResponse(
                status_error=_http_status_error(USERINFO_URL)
            )
            cb_userinfo = await client.get(
                "/api/auth/oidc/callback",
                params={"code": "c", "state": payload["state"]},
                headers=state_header,
            )
            _assert_error(cb_userinfo, 502, "oidc_unavailable")
            _assert_state_cookie_cleared(cb_userinfo)
    finally:
        auth_logger.disabled = was_disabled

    for response in (
        login_fail,
        provider_error,
        cb_discovery,
        cb_token,
        cb_missing_id,
        cb_bad_id,
        cb_jwks,
        cb_userinfo,
    ):
        assert CLIENT_SECRET not in response.text
    assert CLIENT_SECRET not in caplog.text
    assert "auth-code-1" not in caplog.text
    assert str(payload["verifier"]) not in caplog.text


async def test_state_cookie_validation_missing_wrong_expired_tampered(
    client: AsyncClient,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    # Missing state cookie.
    client.cookies.clear()
    missing = await client.get("/api/auth/oidc/callback", params={"code": "c", "state": "state-1"})
    _assert_error(missing, 400, "oidc_invalid_state")
    _assert_state_cookie_cleared(missing)

    # Mismatched state parameter (valid cookie).
    _login, payload = await _begin_login(client)
    raw_cookie = client.cookies.get(oidc.OIDC_STATE_COOKIE)
    assert raw_cookie
    client.cookies.clear()
    mismatch = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "c", "state": "wrong-state"},
        headers={"Cookie": f"{oidc.OIDC_STATE_COOKIE}={raw_cookie}"},
    )
    _assert_error(mismatch, 400, "oidc_invalid_state")
    _assert_state_cookie_cleared(mismatch)

    # Tampered state cookie.
    tampered_value = ("0" if raw_cookie[0] != "0" else "1") + raw_cookie[1:]
    tampered = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "c", "state": payload["state"]},
        headers={"Cookie": f"{oidc.OIDC_STATE_COOKIE}={tampered_value}"},
    )
    _assert_error(tampered, 400, "oidc_invalid_state")
    _assert_state_cookie_cleared(tampered)

    # Expired signed state cookie.
    key = oidc.state_cookie_key(settings.config_dir)
    expired_value = oidc.encode_state_cookie(
        {
            "state": payload["state"],
            "verifier": payload["verifier"],
            "nonce": payload["nonce"],
            "next": "/",
        },
        key,
        now=time.time() - oidc.STATE_MAX_AGE_SECONDS - 10,
    )
    expired = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "c", "state": payload["state"]},
        headers={"Cookie": f"{oidc.OIDC_STATE_COOKIE}={expired_value}"},
    )
    _assert_error(expired, 400, "oidc_invalid_state")
    _assert_state_cookie_cleared(expired)


async def test_callback_service_failure_is_auth_unavailable_and_clears_state(
    client: AsyncClient,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _login, payload = await _begin_login(client)
    token = _id_token(rsa_key, nonce=str(payload["nonce"]))
    fake_http.post_responses[TOKEN_URL] = FakeResponse({"id_token": token, "access_token": "at"})
    fake_http.get_responses[USERINFO_URL] = FakeResponse({"sub": "user-123", **PROFILE})

    async def boom(self: AuthService, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(AuthService, "login_complete", boom)
    response = await client.get(
        "/api/auth/oidc/callback",
        params={"code": "c", "state": payload["state"]},
    )
    _assert_error(response, 503, "auth_unavailable")
    _assert_state_cookie_cleared(response)


# ------------------------------------------------------------------ next guard


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "/"),
        ("", "/"),
        ("/", "/"),
        ("/episodes?x=1#top", "/episodes?x=1#top"),
        ("//evil.example.test", "/"),
        ("https://evil.example.test/x", "/"),
        ("/\\evil.example.test", "/"),
        ("/path\\backslash", "/"),
        ("/line\r\nbreak", "/"),
        ("/nul\x00byte", "/"),
        ("/del\x7fchar", "/"),
        ("/login", "/"),
        ("/api/auth/oidc/login", "/"),
        ("/api/auth/oidc/callback", "/"),
        ("shows", "/"),
    ],
)
def test_next_validation_rejects_open_redirects_and_controls(
    raw: str | None, expected: str
) -> None:
    assert _validated_next(raw) == expected


async def test_login_and_callback_sanitize_next(
    client: AsyncClient,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    response, payload = await _begin_login(client, next_path="https%3A%2F%2Fevil.example.test%2Fx")
    assert response.status_code == 302
    assert payload["next"] == "/"
    client.cookies.clear()

    callback, _ = await _complete_login(
        client, fake_http, rsa_key, next_path="%2F%2Fevil.example.test"
    )
    assert callback.status_code == 302
    assert callback.headers["location"] == "/"


# --------------------------------------------------------------- cookie Secure


@pytest.mark.parametrize(
    ("base_url", "cookie_secure", "expect_secure"),
    [
        ("http://test", False, False),
        ("https://test", False, True),
        ("http://test", True, True),
    ],
)
async def test_cookie_secure_flags_follow_scheme_and_setting(
    client: AsyncClient,
    uow: UnitOfWork,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
    base_url: str,
    cookie_secure: bool,
    expect_secure: bool,
) -> None:
    await _configure_oidc(uow, cookie_secure=cookie_secure)
    async with AsyncClient(transport=ASGITransport(app=app), base_url=base_url) as scoped_client:
        login_response, _payload = await _begin_login(scoped_client)
        state_header = _set_cookie_headers(login_response, oidc.OIDC_STATE_COOKIE)[0]
        state_attrs = _cookie_attributes(state_header)
        assert ("secure" in state_attrs) is expect_secure

        second_login, payload = await _begin_login(scoped_client)
        state_cookie_header = _set_cookie_headers(second_login, oidc.OIDC_STATE_COOKIE)[0]
        state_cookie_pair = state_cookie_header.split(";", 1)[0]
        token = _id_token(rsa_key, nonce=str(payload["nonce"]))
        fake_http.post_responses[TOKEN_URL] = FakeResponse(
            {"id_token": token, "access_token": "at"}
        )
        fake_http.get_responses[USERINFO_URL] = FakeResponse({"sub": "user-123", **PROFILE})
        callback = await scoped_client.get(
            "/api/auth/oidc/callback",
            params={"code": "c", "state": payload["state"]},
            headers={"Cookie": state_cookie_pair},
        )
        assert callback.status_code == 302, callback.text
        session_header = _set_cookie_headers(callback, SESSION_COOKIE)[0]
        assert ("secure" in _cookie_attributes(session_header)) is expect_secure
        cleared_header = _set_cookie_headers(callback, oidc.OIDC_STATE_COOKIE)[0]
        assert ("secure" in _cookie_attributes(cleared_header)) is expect_secure


# ------------------------------------------------------------------ WebSocket


async def _run_websocket(path: str, headers: list[tuple[bytes, bytes]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    receive_calls = 0

    async def receive() -> dict[str, Any]:
        nonlocal receive_calls
        receive_calls += 1
        if receive_calls == 1:
            return {"type": "websocket.connect"}
        if receive_calls == 2:
            return {"type": "websocket.receive", "text": "stop"}
        return {"type": "websocket.disconnect", "code": 1000}

    all_headers = [(b"host", b"test"), *headers]
    scope: dict[str, Any] = {
        "type": "websocket",
        "path": path,
        "headers": all_headers,
        "query_string": b"",
        "subprotocols": [],
        "state": {},
        "app": app,
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    return messages


async def test_websocket_gate_requires_session_and_accepts_valid_session(
    client: AsyncClient,
    configured_oidc: None,
    fake_http: FakeHttp,
    rsa_key: RSAKey,
) -> None:
    # Ensure the shared test UoW override is installed for the middleware.
    assert client

    async def job_feed() -> list[dict[str, Any]]:
        return []

    from app.api.websocket import get_job_feed

    app.dependency_overrides[get_job_feed] = lambda: job_feed
    try:
        missing = await _run_websocket("/ws/jobs", [])
        assert missing[0]["type"] == "websocket.close"
        assert missing[0]["code"] == 1008
        assert all(message["type"] != "websocket.accept" for message in missing)

        invalid = await _run_websocket("/ws/jobs", [(b"cookie", b"dossier_session=not-a-session")])
        assert invalid[0] == {"type": "websocket.close", "code": 1008}

        raw_token, _csrf, _body = await _login_session(client, fake_http, rsa_key)
        messages = await _run_websocket(
            "/ws/jobs", [(b"cookie", f"{SESSION_COOKIE}={raw_token}".encode("ascii"))]
        )
        assert messages[0]["type"] == "websocket.accept"
        job_pushes = [
            json.loads(message["text"])
            for message in messages
            if message["type"] == "websocket.send"
        ]
        assert job_pushes
        assert job_pushes[0]["type"] == "jobs"
    finally:
        app.dependency_overrides.pop(get_job_feed, None)


async def test_websocket_rejected_when_misconfigured(client: AsyncClient, uow: UnitOfWork) -> None:
    assert client  # the shared test UoW override feeds the middleware refresh
    await _configure_oidc(uow, issuer="", client_id="", redirect_uri="")
    messages = await _run_websocket("/ws/jobs", [])
    assert messages == [{"type": "websocket.close", "code": 1008}]


# ------------------------------------------------------------- auth unavailable


async def test_session_lookup_error_is_503_auth_unavailable_without_secrets(
    client: AsyncClient,
    configured_oidc: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_sentinel = "raw-session-token-sentinel-123"

    async def boom(self: AuthService, raw_cookie_token: str | None) -> Any:
        raise RuntimeError(f"database down while resolving {raw_cookie_token}")

    monkeypatch.setattr(AuthService, "resolve_session", boom)
    api_logger = logging.getLogger("dossier.api")
    was_disabled = api_logger.disabled
    api_logger.disabled = False
    try:
        with caplog.at_level(logging.WARNING, logger="dossier.api"):
            protected = await client.get(
                "/api/shows",
                headers={"Cookie": f"{SESSION_COOKIE}={raw_sentinel}"},
            )
            _assert_error(protected, 503, "auth_unavailable")
            probe = await client.get(
                "/api/auth/session",
                headers={"Cookie": f"{SESSION_COOKIE}={raw_sentinel}"},
            )
            _assert_error(probe, 503, "auth_unavailable")
    finally:
        api_logger.disabled = was_disabled

    assert raw_sentinel not in protected.text
    assert raw_sentinel not in probe.text
    assert raw_sentinel not in caplog.text
    assert "RuntimeError" in caplog.text
