"""Unit tests for the framework-free OIDC protocol, state key and cookie primitives."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx
import pytest
from joserfc import jwt as jose_jwt
from joserfc.jwk import RSAKey

from app.core import oidc

REPO_ISSUER = "https://issuer.example.test"
CLIENT_ID = "dossier-client"
NONCE = "nonce-abc123"
NOW = 1_800_000_000.0
DROP = object()


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_json(value: Any) -> str:
    return _b64url(json.dumps(value).encode("utf-8"))


@pytest.fixture(scope="session")
def rsa_key() -> RSAKey:
    return RSAKey.generate_key(2048)


@pytest.fixture(scope="session")
def other_rsa_key() -> RSAKey:
    return RSAKey.generate_key(2048)


def _jwks(private_key: RSAKey, *, kid: str = "test-key") -> dict[str, Any]:
    public = private_key.as_dict(private=False)
    public.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return {"keys": [public]}


def _claims(**overrides: Any) -> dict[str, Any]:
    claims: dict[str, Any] = {
        "iss": REPO_ISSUER,
        "aud": CLIENT_ID,
        "exp": NOW + 300,
        "iat": NOW - 10,
        "sub": "user-123",
        "nonce": NONCE,
        "email": "person@example.test",
        "name": "Example Person",
    }
    for key, value in overrides.items():
        if value is DROP:
            claims.pop(key, None)
        else:
            claims[key] = value
    return claims


def _id_token(
    private_key: RSAKey,
    claims: Mapping[str, Any] | None = None,
    *,
    alg: str = "RS256",
    kid: str = "test-key",
) -> str:
    return jose_jwt.encode(
        {"alg": alg, "kid": kid, "typ": "JWT"},
        dict(claims if claims is not None else _claims()),
        private_key,
    )


def _doc(**overrides: Any) -> oidc.OidcDiscoveryDoc:
    values: dict[str, Any] = {
        "issuer": REPO_ISSUER,
        "authorization_endpoint": f"{REPO_ISSUER}/authorize",
        "token_endpoint": f"{REPO_ISSUER}/token",
        "jwks_uri": f"{REPO_ISSUER}/jwks",
        "userinfo_endpoint": f"{REPO_ISSUER}/userinfo",
        "metadata": {},
    }
    values.update(overrides)
    return oidc.OidcDiscoveryDoc(**values)


class FakeResponse:
    def __init__(
        self,
        payload: Any = None,
        *,
        error: Exception | None = None,
        json_error: Exception | None = None,
        status_error: Exception | None = None,
    ) -> None:
        self.payload = payload
        self.error = error
        self.json_error = json_error
        self.status_error = status_error

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    def json(self) -> Any:
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeClient:
    """In-memory provider behind Authlib's httpx transport seam."""

    def __init__(
        self,
        *,
        get_response: FakeResponse | None = None,
        post_response: FakeResponse | None = None,
    ) -> None:
        self.get_response = get_response or FakeResponse({})
        self.post_response = post_response or FakeResponse({})
        self.get_calls: list[tuple[str, str | None]] = []
        self.post_calls: list[tuple[str, dict[str, str] | None]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        data = dict(parse_qsl(request.content.decode("utf-8"))) if request.content else None
        if request.method == "GET":
            self.get_calls.append((str(request.url), request.headers.get("authorization")))
            fake = self.get_response
        else:
            self.post_calls.append((str(request.url), data))
            fake = self.post_response
        if fake.status_error is not None:
            raise fake.status_error
        content = b"not json" if fake.json_error else json.dumps(fake.payload).encode()
        return httpx.Response(
            200,
            content=content,
            headers={"content-type": "application/json"},
        )


def _install_http(
    monkeypatch: pytest.MonkeyPatch,
    *,
    get_response: FakeResponse | None = None,
    post_response: FakeResponse | None = None,
) -> FakeClient:
    client = FakeClient(get_response=get_response, post_response=post_response)
    monkeypatch.setattr(oidc, "_make_transport", lambda: httpx.MockTransport(client.handle))
    return client


# ------------------------------------------------------------------- PKCE


def test_new_pkce_pair_is_s256_and_url_safe() -> None:
    verifier, challenge = oidc.new_pkce_pair()
    other_verifier, other_challenge = oidc.new_pkce_pair()

    assert verifier != other_verifier
    assert challenge != other_challenge
    assert len(verifier) == 43
    assert "=" not in verifier
    assert verifier.replace("-", "").replace("_", "").isalnum()
    expected = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    assert challenge == expected


def test_build_authorize_url_sets_pkce_and_scope_params() -> None:
    doc = _doc()
    url = oidc.build_authorize_url(
        doc,
        client_id=CLIENT_ID,
        redirect_uri="https://app.example.test/api/auth/oidc/callback",
        state="state-1",
        nonce=NONCE,
        challenge="challenge-1",
    )
    parts = urlsplit(url)
    params = parse_qs(parts.query)

    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == doc.authorization_endpoint
    assert params["client_id"] == [CLIENT_ID]
    assert params["response_type"] == ["code"]
    assert params["redirect_uri"] == ["https://app.example.test/api/auth/oidc/callback"]
    assert params["scope"] == [oidc.SCOPES]
    assert params["state"] == ["state-1"]
    assert params["nonce"] == [NONCE]
    assert params["code_challenge"] == ["challenge-1"]
    assert params["code_challenge_method"] == ["S256"]


def test_build_authorize_url_merges_endpoint_query_and_omits_empty_state() -> None:
    # Authlib's grant encoder preserves the endpoint's own query parameters
    # (the former local builder appended a second "?") and only emits state
    # when it is truthy.
    doc = _doc(authorization_endpoint=f"{REPO_ISSUER}/authorize?prompt=login")
    url = oidc.build_authorize_url(
        doc,
        client_id=CLIENT_ID,
        redirect_uri="https://app.example.test/api/auth/oidc/callback",
        state="",
        nonce=NONCE,
        challenge="challenge-1",
    )

    assert url.count("?") == 1
    params = parse_qs(urlsplit(url).query, keep_blank_values=True)
    assert params["prompt"] == ["login"]
    assert params["client_id"] == [CLIENT_ID]
    assert "state" not in params
    assert params["nonce"] == [NONCE]
    assert params["code_challenge"] == ["challenge-1"]


# ------------------------------------------------------------ state cookie


def _state_payload() -> dict[str, str]:
    return {
        "state": "state-1",
        "verifier": "verifier-1",
        "nonce": NONCE,
        "next": "/episodes",
    }


def test_state_cookie_round_trips_and_stamps_expiry() -> None:
    secret = b"k" * 32
    value = oidc.encode_state_cookie(_state_payload(), secret, now=NOW)

    decoded = oidc.decode_state_cookie(value, secret, now=NOW + 1)

    assert decoded is not None
    assert decoded["state"] == "state-1"
    assert decoded["verifier"] == "verifier-1"
    assert decoded["nonce"] == NONCE
    assert decoded["next"] == "/episodes"
    assert decoded["exp"] == int(NOW) + oidc.STATE_MAX_AGE_SECONDS


def test_encode_state_cookie_overwrites_supplied_exp() -> None:
    secret = b"k" * 32
    payload = {**_state_payload(), "exp": "9999999999"}
    value = oidc.encode_state_cookie(payload, secret, now=NOW)

    decoded = oidc.decode_state_cookie(value, secret, now=NOW)

    assert decoded is not None
    assert decoded["exp"] == int(NOW) + oidc.STATE_MAX_AGE_SECONDS


def test_state_cookie_expires_at_exact_boundary() -> None:
    secret = b"k" * 32
    value = oidc.encode_state_cookie(_state_payload(), secret, now=NOW)
    expiry = int(NOW) + oidc.STATE_MAX_AGE_SECONDS

    assert oidc.decode_state_cookie(value, secret, now=expiry - 1) is not None
    assert oidc.decode_state_cookie(value, secret, now=expiry) is None


def test_state_cookie_rejects_tampering_and_wrong_key() -> None:
    secret = b"k" * 32
    value = oidc.encode_state_cookie(_state_payload(), secret, now=NOW)
    encoded, _, signature = value.partition(".")
    tampered_body = _b64url_json({**_state_payload(), "state": "attacker", "exp": 9999999999})

    assert oidc.decode_state_cookie(f"{tampered_body}.{signature}", secret, now=NOW) is None
    tampered_sig = ("0" if signature[0] != "0" else "1") + signature[1:]
    assert oidc.decode_state_cookie(f"{encoded}.{tampered_sig}", secret, now=NOW) is None
    assert oidc.decode_state_cookie(value, b"z" * 32, now=NOW) is None


@pytest.mark.parametrize(
    "value",
    [
        "",
        "no-dot",
        ".signature",
        "encoded.",
        "encoded.sig.extra",
        "!!!.abc",
        "encoded." + "é" * 64,  # non-ASCII signature must reject, not TypeError
    ],
)
def test_state_cookie_rejects_malformed_and_non_ascii_signature(value: str) -> None:
    assert oidc.decode_state_cookie(value, b"k" * 32, now=NOW) is None


def test_state_cookie_rejects_non_object_and_bad_exp() -> None:
    secret = b"k" * 32

    def signed(doc: Any) -> str:
        raw = json.dumps(doc).encode("utf-8")
        sig = hmac.new(secret, raw, hashlib.sha256).hexdigest()
        return f"{_b64url(raw)}.{sig}"

    for payload in (
        ["not", "an", "object"],
        {"exp": True},
        {"exp": "9999999999"},
        {"exp": None},
        {"state": "missing-exp"},
    ):
        assert oidc.decode_state_cookie(signed(payload), secret, now=NOW) is None


# --------------------------------------------------------------- state key


def test_state_key_creates_32_random_bytes_and_persists(tmp_path: Path) -> None:
    oidc.clear_state_key_cache()
    path = oidc.state_key_path(tmp_path)

    raw = oidc.load_or_create_state_key_file(tmp_path)

    assert path == tmp_path / "oidc_state.key"
    assert path.read_bytes() == raw
    assert len(raw) == oidc.STATE_KEY_BYTES
    # Stable read: a fresh call returns the same persisted bytes.
    assert oidc.load_or_create_state_key_file(tmp_path) == raw
    derived = oidc.derive_state_cookie_key(raw)
    assert len(derived) == 32
    assert derived != raw
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_state_cookie_key_is_cached_per_process_until_cleared(tmp_path: Path) -> None:
    oidc.clear_state_key_cache()
    first = oidc.state_cookie_key(tmp_path)
    path = oidc.state_key_path(tmp_path)
    original = path.read_bytes()
    replacement = bytes([(byte + 1) % 256 for byte in original])
    path.write_bytes(replacement)

    # Read-once-per-path cache: same process keeps its loaded key.
    assert oidc.state_cookie_key(tmp_path) == first

    # Simulated restart re-reads the persisted (changed) file.
    oidc.clear_state_key_cache()
    second = oidc.state_cookie_key(tmp_path)
    assert second == oidc.derive_state_cookie_key(replacement)
    assert second != first


def test_state_key_parent_must_exist(tmp_path: Path) -> None:
    oidc.clear_state_key_cache()
    missing = tmp_path / "missing-config-dir"

    with pytest.raises(oidc.OidcStateKeyError, match="does not exist"):
        oidc.load_or_create_state_key_file(missing)

    assert not missing.exists()


def test_state_key_invalid_length_fails_closed_without_overwriting(tmp_path: Path) -> None:
    path = oidc.state_key_path(tmp_path)
    path.write_bytes(b"short-key")

    with pytest.raises(oidc.OidcStateKeyError, match="exactly 32 bytes") as caught:
        oidc.load_or_create_state_key_file(tmp_path)

    assert str(path) in str(caught.value)
    assert "short-key" not in str(caught.value)
    assert path.read_bytes() == b"short-key"


def test_state_key_race_reads_the_winner_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = oidc.state_key_path(tmp_path)
    winner = bytes(range(32))
    real_open = os.open

    def racing_open(target: Any, flags: int, mode: int = 0o777) -> int:
        if Path(target) == path:
            path.write_bytes(winner)
            raise FileExistsError
        return real_open(target, flags, mode)

    monkeypatch.setattr(os, "open", racing_open)

    assert oidc.load_or_create_state_key_file(tmp_path) == winner


def test_derive_state_cookie_key_rejects_wrong_length() -> None:
    with pytest.raises(oidc.OidcStateKeyError, match="exactly 32 bytes"):
        oidc.derive_state_cookie_key(b"short")


# ---------------------------------------------------------------- discovery


def _discovery_metadata(**overrides: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "issuer": REPO_ISSUER,
        "authorization_endpoint": f"{REPO_ISSUER}/authorize",
        "token_endpoint": f"{REPO_ISSUER}/token",
        "jwks_uri": f"{REPO_ISSUER}/jwks",
        "userinfo_endpoint": f"{REPO_ISSUER}/userinfo",
        "id_token_signing_alg_values_supported": ["RS256"],
    }
    metadata.update(overrides)
    return metadata


async def test_discovery_success_and_request_url(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _install_http(monkeypatch, get_response=FakeResponse(_discovery_metadata()))

    doc = await oidc.fetch_discovery(f"{REPO_ISSUER}/")

    assert client.get_calls == [(f"{REPO_ISSUER}/.well-known/openid-configuration", None)]
    assert doc.issuer == REPO_ISSUER
    assert doc.authorization_endpoint == f"{REPO_ISSUER}/authorize"
    assert doc.token_endpoint == f"{REPO_ISSUER}/token"
    assert doc.jwks_uri == f"{REPO_ISSUER}/jwks"
    assert doc.userinfo_endpoint == f"{REPO_ISSUER}/userinfo"
    assert doc.metadata["issuer"] == REPO_ISSUER


@pytest.mark.parametrize(
    "overrides",
    [
        {"issuer": "https://evil.example.test"},
        {"issuer": ""},
        {"issuer": "/"},
        {"issuer": 123},
        {"authorization_endpoint": ""},
        {"authorization_endpoint": None},
        {"token_endpoint": ""},
        {"token_endpoint": ["https://issuer.example.test/token"]},
        {"jwks_uri": "   "},
        {"jwks_uri": DROP},
    ],
)
async def test_discovery_rejects_bad_issuer_or_endpoints(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any]
) -> None:
    metadata = _discovery_metadata()
    for key, value in overrides.items():
        if value is DROP:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    _install_http(monkeypatch, get_response=FakeResponse(metadata))

    with pytest.raises(oidc.OidcDiscoveryError):
        await oidc.fetch_discovery(REPO_ISSUER)


@pytest.mark.parametrize("supported", [["HS256", "none"], [], [{"alg": "RS256"}], [123]])
async def test_discovery_rejects_no_allowed_alg(
    monkeypatch: pytest.MonkeyPatch, supported: list[Any]
) -> None:
    metadata = _discovery_metadata(id_token_signing_alg_values_supported=supported)
    _install_http(monkeypatch, get_response=FakeResponse(metadata))

    with pytest.raises(oidc.OidcDiscoveryError, match="signing algorithm"):
        await oidc.fetch_discovery(REPO_ISSUER)


async def test_discovery_accepts_mixed_alg_list_containing_allowlisted_str(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _discovery_metadata(
        id_token_signing_alg_values_supported=[{"not": "a string"}, "RS384"]
    )
    _install_http(monkeypatch, get_response=FakeResponse(metadata))

    doc = await oidc.fetch_discovery(REPO_ISSUER)

    assert doc.issuer == REPO_ISSUER


async def test_discovery_missing_userinfo_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = _discovery_metadata()
    metadata.pop("userinfo_endpoint")
    metadata.pop("id_token_signing_alg_values_supported")
    _install_http(monkeypatch, get_response=FakeResponse(metadata))

    doc = await oidc.fetch_discovery(REPO_ISSUER)

    assert doc.userinfo_endpoint is None


async def test_discovery_blank_issuer_is_coded_error() -> None:
    with pytest.raises(oidc.OidcDiscoveryError):
        await oidc.fetch_discovery("   ")


async def test_discovery_http_and_json_failures_are_coded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("GET", f"{REPO_ISSUER}/.well-known/openid-configuration")
    status = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(500, request=request)
    )
    _install_http(monkeypatch, get_response=FakeResponse(status_error=status))
    with pytest.raises(oidc.OidcDiscoveryError):
        await oidc.fetch_discovery(REPO_ISSUER)

    _install_http(monkeypatch, get_response=FakeResponse(json_error=ValueError("bad json")))
    with pytest.raises(oidc.OidcDiscoveryError):
        await oidc.fetch_discovery(REPO_ISSUER)

    _install_http(monkeypatch, get_response=FakeResponse(["not", "object"]))
    with pytest.raises(oidc.OidcDiscoveryError, match="non-object"):
        await oidc.fetch_discovery(REPO_ISSUER)


# ------------------------------------------------------------- exchange code


async def test_exchange_code_posts_client_secret_only_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _install_http(
        monkeypatch,
        post_response=FakeResponse({"access_token": "at", "id_token": "it"}),
    )
    doc = _doc()

    token = await oidc.exchange_code(
        doc,
        code="code-1",
        code_verifier="verifier-1",
        redirect_uri="https://app.example.test/callback",
        client_id=CLIENT_ID,
        client_secret="top-secret",
    )

    assert token == {"access_token": "at", "id_token": "it"}
    assert client.post_calls == [
        (
            doc.token_endpoint,
            {
                "grant_type": "authorization_code",
                "code": "code-1",
                "redirect_uri": "https://app.example.test/callback",
                "client_id": CLIENT_ID,
                "code_verifier": "verifier-1",
                "client_secret": "top-secret",
            },
        )
    ]


async def test_exchange_code_omits_empty_client_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _install_http(monkeypatch, post_response=FakeResponse({"id_token": "it"}))

    await oidc.exchange_code(
        _doc(),
        code="code-1",
        code_verifier="verifier-1",
        redirect_uri="https://app.example.test/callback",
        client_id=CLIENT_ID,
        client_secret="",
    )

    _, form = client.post_calls[0]
    assert form is not None
    assert "client_secret" not in form


async def test_exchange_code_http_error_and_error_payload_are_coded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", f"{REPO_ISSUER}/token")
    status = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(400, request=request)
    )
    _install_http(monkeypatch, post_response=FakeResponse(status_error=status))
    with pytest.raises(oidc.OidcTokenError) as caught:
        await oidc.exchange_code(
            _doc(),
            code="c",
            code_verifier="v",
            redirect_uri="https://app.example.test/callback",
            client_id=CLIENT_ID,
            client_secret="secret-sentinel",
        )
    assert "secret-sentinel" not in str(caught.value)

    _install_http(monkeypatch, post_response=FakeResponse({"error": "invalid_grant"}))
    with pytest.raises(oidc.OidcTokenError, match="error response"):
        await oidc.exchange_code(
            _doc(),
            code="c",
            code_verifier="v",
            redirect_uri="https://app.example.test/callback",
            client_id=CLIENT_ID,
            client_secret="",
        )

    # Deliberate parity change after the Authlib migration: a non-object
    # token response is reported by Authlib as a token-exchange failure
    # (the local client reported it as an error response).
    _install_http(monkeypatch, post_response=FakeResponse(["not", "object"]))
    with pytest.raises(oidc.OidcTokenError, match="token exchange failed"):
        await oidc.exchange_code(
            _doc(),
            code="c",
            code_verifier="v",
            redirect_uri="https://app.example.test/callback",
            client_id=CLIENT_ID,
            client_secret="",
        )


async def test_exchange_code_rejects_falsy_error_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deliberate parity change after the Authlib migration: Authlib rejects
    # any token response carrying an "error" key, truthy or not. The local
    # client returned falsy error values as-is.
    for payload in ({"error": ""}, {"error": None, "access_token": "at"}):
        _install_http(monkeypatch, post_response=FakeResponse(payload))
        with pytest.raises(oidc.OidcTokenError, match="error response"):
            await oidc.exchange_code(
                _doc(),
                code="c",
                code_verifier="v",
                redirect_uri="https://app.example.test/callback",
                client_id=CLIENT_ID,
                client_secret="",
            )


# -------------------------------------------------------------- id_token


async def test_validate_id_token_accepts_valid_token_with_explicit_jwks(
    rsa_key: RSAKey,
) -> None:
    claims = await oidc.validate_id_token(
        _id_token(rsa_key),
        _doc(),
        nonce=NONCE,
        client_id=CLIENT_ID,
        now=NOW,
        jwks=_jwks(rsa_key),
    )

    assert claims["sub"] == "user-123"
    assert claims["email"] == "person@example.test"
    assert claims["iss"] == REPO_ISSUER


async def test_validate_id_token_fetches_jwks_when_not_supplied(
    monkeypatch: pytest.MonkeyPatch, rsa_key: RSAKey
) -> None:
    client = _install_http(monkeypatch, get_response=FakeResponse(_jwks(rsa_key)))

    claims = await oidc.validate_id_token(
        _id_token(rsa_key),
        _doc(),
        nonce=NONCE,
        client_id=CLIENT_ID,
        now=NOW,
    )

    assert claims["sub"] == "user-123"
    assert client.get_calls == [(f"{REPO_ISSUER}/jwks", None)]


async def test_validate_id_token_rejects_malformed_and_disallowed_algs(
    rsa_key: RSAKey,
) -> None:
    bad_tokens = [
        "",
        "no-dot",
        ".payload.sig",
        f"{_b64url(b'not-json')}.payload.sig",
        f"{_b64url_json(['not', 'object'])}.payload.sig",
        f"{_b64url_json({'alg': 'none'})}.payload.sig",
        f"{_b64url_json({'alg': 'HS256'})}.payload.sig",
        f"{_b64url_json({'alg': ['RS256']})}.payload.sig",
        f"{_b64url_json({'alg': {'name': 'RS256'}})}.payload.sig",
        f"{_b64url_json({'alg': None})}.payload.sig",
    ]
    for token in bad_tokens:
        with pytest.raises(oidc.InvalidIdTokenError):
            await oidc.validate_id_token(
                token,
                _doc(),
                nonce=NONCE,
                client_id=CLIENT_ID,
                now=NOW,
                jwks=_jwks(rsa_key),
            )


async def test_validate_id_token_rejects_bad_signature(
    rsa_key: RSAKey, other_rsa_key: RSAKey
) -> None:
    signed_by_other = _id_token(other_rsa_key)
    with pytest.raises(oidc.InvalidIdTokenError):
        await oidc.validate_id_token(
            signed_by_other,
            _doc(),
            nonce=NONCE,
            client_id=CLIENT_ID,
            now=NOW,
            jwks=_jwks(rsa_key),
        )

    valid = _id_token(rsa_key)
    header, payload, signature = valid.split(".")
    tampered = f"{header}.{payload}.{signature[:-4]}AAAA"
    with pytest.raises(oidc.InvalidIdTokenError):
        await oidc.validate_id_token(
            tampered,
            _doc(),
            nonce=NONCE,
            client_id=CLIENT_ID,
            now=NOW,
            jwks=_jwks(rsa_key),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://other-issuer.example.test"},
        {"iss": ""},
        {"iss": DROP},
        {"iss": 5},
        {"aud": "other-client"},
        {"aud": [CLIENT_ID, "other-client"]},  # multi-aud requires matching azp
        {"aud": [CLIENT_ID, 7]},
        {"aud": []},
        {"aud": DROP},
        {"aud": CLIENT_ID, "azp": "other-client"},  # azp present must match
        {"aud": [CLIENT_ID, "other-client"], "azp": "other-client"},
        {"exp": DROP},
        {"exp": "9999999999"},
        {"exp": True},
        {"exp": float("nan")},
        {"exp": float("inf")},
        {"exp": int(NOW) - 61},  # just past 60s leeway
        {"nbf": int(NOW) + 61},
        {"nbf": "soon"},
        {"nbf": None},
        {"iat": int(NOW) + 61},
        {"iat": "recent"},
        {"sub": DROP},
        {"sub": ""},
        {"sub": 123},
        {"nonce": "wrong-nonce"},
        {"nonce": DROP},
        {"nonce": 123},
        {"nonce": "nonce-\u00e9"},  # non-ASCII nonce claim: reject, no TypeError
    ],
)
async def test_validate_id_token_rejects_invalid_claims(
    rsa_key: RSAKey, overrides: dict[str, Any]
) -> None:
    token = _id_token(rsa_key, _claims(**overrides))
    with pytest.raises(oidc.InvalidIdTokenError):
        await oidc.validate_id_token(
            token,
            _doc(),
            nonce=NONCE,
            client_id=CLIENT_ID,
            now=NOW,
            jwks=_jwks(rsa_key),
        )


async def test_validate_id_token_accepts_multi_aud_with_matching_azp(
    rsa_key: RSAKey,
) -> None:
    claims = await oidc.validate_id_token(
        _id_token(rsa_key, _claims(aud=[CLIENT_ID, "other"], azp=CLIENT_ID)),
        _doc(),
        nonce=NONCE,
        client_id=CLIENT_ID,
        now=NOW,
        jwks=_jwks(rsa_key),
    )
    assert claims["aud"] == [CLIENT_ID, "other"]


async def test_validate_id_token_leeway_boundaries(rsa_key: RSAKey) -> None:
    # Exactly at leeway edge is still valid; one second beyond fails.
    token = _id_token(
        rsa_key,
        _claims(
            exp=int(NOW) - 60,
            nbf=int(NOW) + 60,
            iat=int(NOW) + 60,
        ),
    )
    claims = await oidc.validate_id_token(
        token,
        _doc(),
        nonce=NONCE,
        client_id=CLIENT_ID,
        now=NOW,
        jwks=_jwks(rsa_key),
        leeway=60,
    )
    assert claims["sub"] == "user-123"


async def test_validate_id_token_rejects_non_ascii_expected_nonce_without_type_error(
    rsa_key: RSAKey,
) -> None:
    with pytest.raises(oidc.InvalidIdTokenError):
        await oidc.validate_id_token(
            _id_token(rsa_key),
            _doc(),
            nonce="nonce-\u00e9",
            client_id=CLIENT_ID,
            now=NOW,
            jwks=_jwks(rsa_key),
        )


# --------------------------------------------------------------- userinfo


async def test_fetch_userinfo_uses_bearer_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _install_http(
        monkeypatch,
        get_response=FakeResponse(
            {"sub": "user-123", "preferred_username": "person", "email": "e@example.test"}
        ),
    )

    userinfo = await oidc.fetch_userinfo(_doc(), "access-token")

    assert userinfo["preferred_username"] == "person"
    assert client.get_calls == [(f"{REPO_ISSUER}/userinfo", "Bearer access-token")]


async def test_fetch_userinfo_failures_are_coded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(oidc.OidcTokenError, match="no userinfo"):
        await oidc.fetch_userinfo(_doc(userinfo_endpoint=None), "access-token")
    with pytest.raises(oidc.OidcTokenError, match="access token"):
        await oidc.fetch_userinfo(_doc(), "")

    _install_http(monkeypatch, get_response=FakeResponse(json_error=ValueError("bad")))
    with pytest.raises(oidc.OidcTokenError):
        await oidc.fetch_userinfo(_doc(), "access-token")


def test_merge_userinfo_claims_id_token_wins_and_groups_not_backfilled() -> None:
    id_claims = _claims(groups=["admins"], email="id@example.test", name=DROP)
    userinfo = {
        "sub": "user-123",
        "email": "userinfo@example.test",
        "name": "Userinfo Name",
        "preferred_username": "person",
        "groups": ["reviewers"],
    }

    merged = oidc.merge_userinfo_claims(id_claims, userinfo)

    assert merged["email"] == "id@example.test"  # id_token claim wins
    assert merged["name"] == "Userinfo Name"  # missing id_token claim filled
    assert merged["preferred_username"] == "person"
    assert merged["groups"] == ["admins"]  # never overridden by userinfo

    no_id_groups = oidc.merge_userinfo_claims(_claims(), {"sub": "user-123", "groups": ["admins"]})
    assert "groups" not in no_id_groups  # never backfilled from userinfo


@pytest.mark.parametrize(
    "userinfo",
    [
        {"sub": "different-user"},
        {"sub": None},
        {"sub": 123},
        {"sub": ""},
        {"email": "no-sub@example.test"},
    ],
)
def test_merge_userinfo_claims_rejects_missing_or_mismatched_sub(
    userinfo: dict[str, Any],
) -> None:
    with pytest.raises(oidc.OidcTokenError, match="does not match"):
        oidc.merge_userinfo_claims(_claims(), userinfo)


async def test_merge_userinfo_skips_when_not_advertised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def unexpected_fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(oidc, "fetch_userinfo", unexpected_fetch)
    claims = _claims()
    merged = await oidc.merge_userinfo(_doc(userinfo_endpoint=None), claims, access_token=None)
    assert merged == claims
    assert merged is not claims
    assert called is False


async def test_merge_userinfo_fetches_when_advertised_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_http(
        monkeypatch,
        get_response=FakeResponse({"sub": "user-123", "preferred_username": "person"}),
    )

    merged = await oidc.merge_userinfo(_doc(), _claims(), access_token="access-token")

    assert merged["preferred_username"] == "person"
    assert merged["email"] == "person@example.test"


async def test_merge_userinfo_missing_access_token_or_fetch_failure_is_coded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(oidc.OidcTokenError, match="access_token"):
        await oidc.merge_userinfo(_doc(), _claims(), access_token=None)
    with pytest.raises(oidc.OidcTokenError, match="access_token"):
        await oidc.merge_userinfo(_doc(), _claims(), access_token="")

    _install_http(
        monkeypatch,
        get_response=FakeResponse({"sub": "other-user", "email": "x@example.test"}),
    )
    with pytest.raises(oidc.OidcTokenError, match="does not match"):
        await oidc.merge_userinfo(_doc(), _claims(), access_token="access-token")

    _install_http(monkeypatch, get_response=FakeResponse(json_error=ValueError("bad")))
    with pytest.raises(oidc.OidcTokenError):
        await oidc.merge_userinfo(_doc(), _claims(), access_token="access-token")


# --------------------------------------------------------- allowed groups


def test_groups_allowed_empty_allowlist_permits_any_authenticated_subject() -> None:
    assert oidc.groups_allowed({}, None) is True
    assert oidc.groups_allowed({}, []) is True
    assert oidc.groups_allowed({"groups": ["admins"]}, []) is True
    assert oidc.groups_allowed({}, ["", "   "]) is True


def test_groups_allowed_requires_string_list_intersection() -> None:
    assert oidc.groups_allowed({"groups": ["admins", "x"]}, ["admins"]) is True
    assert oidc.groups_allowed({"groups": ["x"]}, [" admins ", "reviewers"]) is False
    assert oidc.groups_allowed({"groups": ["reviewers"]}, [" admins ", "reviewers"]) is True
    assert oidc.groups_allowed({}, ["admins"]) is False
    assert oidc.groups_allowed({"groups": "admins"}, ["admins"]) is False
    assert oidc.groups_allowed({"groups": {"admins": True}}, ["admins"]) is False
    assert oidc.groups_allowed({"groups": ["admins", 1]}, ["admins"]) is False
    assert oidc.groups_allowed({"groups": None}, ["admins"]) is False
