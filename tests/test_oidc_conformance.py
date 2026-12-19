"""Dossier-local XAPP-01 conformance gate for the pure OIDC mechanics.

This is the Dossier host clause of XAPP-01 (shared `oidc-client` package):
a data-driven matrix pinning the security mechanics of `app/core/oidc.py`
that the existing unit suite leaves unpinned (issuer normalization, JWKS
fail-closed selection, algorithm allowlist, numeric-claim edges, state
cookie body validation, state-key IO errors, discovery normalization,
token exchange and userinfo). The case table is data meant to move
unchanged into the shared `oidc-client` package once it is published.

It needs no database, no network and no wall clock: every `now` is
injected, the RSA key is generated locally and the two HTTP seams are
local fakes. It must never be weakened to accommodate a local copy.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pytest
from joserfc import jwt as jose_jwt
from joserfc.jwk import OctKey, RSAKey

from app.core import oidc

ISSUER = "https://issuer.example.test"
CLIENT_ID = "dossier-client"
NONCE = "nonce-conformance"
NOW = 1_800_000_000.0
DROP = object()


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; override conftest's Postgres migration."""


# ------------------------------------------------------------------ helpers


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_json(value: Any) -> str:
    return _b64url(json.dumps(value).encode("utf-8"))


@pytest.fixture(scope="module")
def rsa_key() -> RSAKey:
    return RSAKey.generate_key(2048)


def _jwks(private_key: RSAKey, *, kid: str = "conformance-key") -> dict[str, Any]:
    public = private_key.as_dict(private=False)
    public.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return {"keys": [public]}


def _claims(**overrides: Any) -> dict[str, Any]:
    claims: dict[str, Any] = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "exp": NOW + 300,
        "iat": NOW - 10,
        "sub": "user-123",
        "nonce": NONCE,
        "email": "person@example.test",
    }
    for key, value in overrides.items():
        if value is DROP:
            claims.pop(key, None)
        else:
            claims[key] = value
    return claims


def _sign(
    claims: Mapping[str, Any],
    *,
    key: RSAKey,
    alg: str = "RS256",
    kid: str = "conformance-key",
) -> str:
    return jose_jwt.encode({"alg": alg, "kid": kid, "typ": "JWT"}, dict(claims), key)


def _doc(**overrides: Any) -> oidc.OidcDiscoveryDoc:
    values: dict[str, Any] = {
        "issuer": ISSUER,
        "authorization_endpoint": f"{ISSUER}/authorize",
        "token_endpoint": f"{ISSUER}/token",
        "jwks_uri": f"{ISSUER}/jwks",
        "userinfo_endpoint": f"{ISSUER}/userinfo",
        "metadata": {},
    }
    values.update(overrides)
    return oidc.OidcDiscoveryDoc(**values)


async def _validate(
    token: Any,
    jwks: Mapping[str, Any] | None,
    *,
    doc: oidc.OidcDiscoveryDoc | None = None,
    nonce: str = NONCE,
    client_id: Any = CLIENT_ID,
    now: float = NOW,
    leeway: float = oidc.ID_TOKEN_LEEWAY_SECONDS,
) -> dict[str, Any]:
    return await oidc.validate_id_token(
        token,
        doc if doc is not None else _doc(),
        nonce=nonce,
        client_id=client_id,
        now=now,
        leeway=leeway,
        jwks=jwks,
    )


class FakeResponse:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


class FakeClient:
    """In-memory provider behind Authlib's httpx transport seam."""

    def __init__(self, *, get_payload: Any = None, post_payload: Any = None) -> None:
        self.get_response = FakeResponse(get_payload)
        self.post_response = FakeResponse(post_payload)
        self.get_calls: list[tuple[str, str | None]] = []
        self.post_calls: list[tuple[str, Mapping[str, str] | None]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        data = dict(parse_qsl(request.content.decode("utf-8"))) if request.content else None
        if request.method == "GET":
            self.get_calls.append((str(request.url), request.headers.get("authorization")))
            payload = self.get_response.payload
        else:
            self.post_calls.append((str(request.url), data))
            payload = self.post_response.payload
        return httpx.Response(200, json=payload)


def _install_http(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any = None,
    *,
    post_payload: Any = None,
) -> FakeClient:
    client = FakeClient(get_payload=payload, post_payload=post_payload)
    monkeypatch.setattr(oidc, "_make_transport", lambda: httpx.MockTransport(client.handle))
    return client


def _metadata(**overrides: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "issuer": ISSUER,
        "authorization_endpoint": f"{ISSUER}/authorize",
        "token_endpoint": f"{ISSUER}/token",
        "jwks_uri": f"{ISSUER}/jwks",
    }
    metadata.update(overrides)
    return metadata


# -------------------------------------------------------- G1 positive control


async def test_positive_control_with_nbf(rsa_key: RSAKey) -> None:
    claims = await _validate(_sign(_claims(nbf=NOW - 5, iat=NOW - 5), key=rsa_key), _jwks(rsa_key))

    assert claims["sub"] == "user-123"
    assert claims["email"] == "person@example.test"


# ------------------------------------------------------------- G2 issuer match


async def test_issuer_is_compared_after_trimming_and_one_trailing_slash(
    rsa_key: RSAKey,
) -> None:
    jwks = _jwks(rsa_key)

    for accepted in (ISSUER + "/", "  " + ISSUER + "/  "):
        claims = await _validate(_sign(_claims(iss=accepted), key=rsa_key), jwks)
        assert claims["iss"] == accepted
    normalized_doc = await _validate(
        _sign(_claims(), key=rsa_key), jwks, doc=_doc(issuer=ISSUER + "/")
    )
    assert normalized_doc["iss"] == ISSUER

    for rejected in (
        ISSUER + "/path",
        "http://issuer.example.test",
        ISSUER.replace("https", "http"),
    ):
        with pytest.raises(oidc.InvalidIdTokenError, match="issuer mismatch"):
            await _validate(_sign(_claims(iss=rejected), key=rsa_key), jwks)


# ---------------------------------------------------------- G3 client_id guard


async def test_client_id_must_be_a_non_empty_string(rsa_key: RSAKey) -> None:
    jwks = _jwks(rsa_key)
    token = _sign(_claims(), key=rsa_key)

    for bad_client_id in ("", None):
        with pytest.raises(oidc.InvalidIdTokenError, match="audience mismatch"):
            await _validate(token, jwks, client_id=bad_client_id)


# ------------------------------------------------------- G4 algorithm allowlist


async def test_algorithm_allowlist_is_exactly_the_rs256_family(rsa_key: RSAKey) -> None:
    expected_algorithms = frozenset({"RS256", "RS384", "RS512"})
    assert expected_algorithms == oidc.ALLOWED_ID_TOKEN_ALGS
    assert "none" not in oidc.ALLOWED_ID_TOKEN_ALGS
    assert "HS256" not in oidc.ALLOWED_ID_TOKEN_ALGS

    lowercase_header = f"{_b64url_json({'alg': 'rs256'})}.payload.signature"
    with pytest.raises(oidc.InvalidIdTokenError, match="algorithm is not allowed"):
        await _validate(lowercase_header, _jwks(rsa_key))


# --------------------------------------- G4b alg none / algorithm confusion


def _unsigned_token(header: Mapping[str, Any], claims: Mapping[str, Any]) -> str:
    """header.payload. with an empty signature, for alg none/missing cases."""

    return f"{_b64url_json(header)}.{_b64url_json(claims)}."


@pytest.mark.parametrize(
    "header",
    [{"alg": "none"}, {"kid": "conformance-key", "typ": "JWT"}],
)
async def test_alg_none_and_missing_alg_are_rejected(
    rsa_key: RSAKey, header: dict[str, Any]
) -> None:
    # The RS* allowlist runs on the parsed header before any signature check.
    with pytest.raises(oidc.InvalidIdTokenError, match="algorithm is not allowed"):
        await _validate(_unsigned_token(header, _claims()), _jwks(rsa_key))


async def test_hs256_alg_confusion_using_public_key_material_is_rejected(
    rsa_key: RSAKey,
) -> None:
    # Classic algorithm confusion: sign HS256 with the RSA public key as the
    # HMAC secret. The header allowlist rejects it before Authlib picks a
    # verifier, so the token never reaches the issuer JWKS key.
    public_material = json.dumps(rsa_key.as_dict(private=False))
    confused = jose_jwt.encode(
        {"alg": "HS256", "kid": "conformance-key"},
        _claims(),
        OctKey.import_key(public_material),
    )
    with pytest.raises(oidc.InvalidIdTokenError, match="algorithm is not allowed"):
        await _validate(confused, _jwks(rsa_key))


# ----------------------------------------------------------- G4c azp matrix


@pytest.mark.parametrize(
    ("overrides", "accepted"),
    [
        # Duplicate audiences still count as multiple audiences: azp needed.
        ({"aud": [CLIENT_ID, CLIENT_ID]}, False),
        ({"aud": [CLIENT_ID, CLIENT_ID], "azp": CLIENT_ID}, True),
        # A present azp is checked even for a single audience.
        ({"azp": CLIENT_ID}, True),
        ({"azp": "other-client"}, False),
        ({"azp": 123}, False),
    ],
)
async def test_azp_matrix(rsa_key: RSAKey, overrides: dict[str, Any], accepted: bool) -> None:
    token = _sign(_claims(**overrides), key=rsa_key)
    if accepted:
        assert (await _validate(token, _jwks(rsa_key)))["sub"] == "user-123"
    else:
        with pytest.raises(oidc.InvalidIdTokenError, match="azp mismatch"):
            await _validate(token, _jwks(rsa_key))


# ------------------------------------------------ G4d expiry leeway boundary


@pytest.mark.parametrize(
    ("exp_offset", "accepted"),
    [
        # Dossier's pinned semantics stay inclusive at the leeway boundary
        # (the local validator accepted now == exp + leeway).
        (-60.0, True),
        (-60.001, False),
        (0.0, True),
    ],
)
async def test_exp_leeway_boundary_is_inclusive(
    rsa_key: RSAKey, exp_offset: float, accepted: bool
) -> None:
    token = _sign(_claims(exp=NOW + exp_offset), key=rsa_key)
    if accepted:
        assert (await _validate(token, _jwks(rsa_key)))["sub"] == "user-123"
    else:
        with pytest.raises(oidc.InvalidIdTokenError, match="expired"):
            await _validate(token, _jwks(rsa_key))


# ------------------------------------------------------ G5 JWKS fail-closed


async def test_jwks_fetch_and_key_selection_fail_closed(
    monkeypatch: pytest.MonkeyPatch, rsa_key: RSAKey
) -> None:
    _install_http(monkeypatch, {"keys": []})
    with pytest.raises(oidc.OidcTokenError, match="no keys"):
        await oidc.fetch_jwks(_doc())

    _install_http(monkeypatch, {"keys": "not-a-list"})
    with pytest.raises(oidc.OidcTokenError, match="no keys"):
        await oidc.fetch_jwks(_doc())

    with pytest.raises(oidc.InvalidIdTokenError):
        await _validate(_sign(_claims(), key=rsa_key), {"keys": []})

    with pytest.raises(oidc.InvalidIdTokenError):
        await _validate(_sign(_claims(), key=rsa_key), _jwks(rsa_key, kid="other-kid"))


# --------------------------------------------------- G6 malformed token inputs


async def test_malformed_token_inputs_raise_the_coded_error(rsa_key: RSAKey) -> None:
    jwks = _jwks(rsa_key)

    for malformed in (123, None, b"bytes"):
        with pytest.raises(oidc.InvalidIdTokenError, match="malformed"):
            await _validate(malformed, jwks)

    with pytest.raises(oidc.InvalidIdTokenError, match="malformed id_token header"):
        await _validate("!!!.payload.signature", jwks)


# ------------------------------------------------- G7 numeric claim type edges


async def test_numeric_claim_type_edges_and_optional_iat(rsa_key: RSAKey) -> None:
    jwks = _jwks(rsa_key)

    for overrides in (
        {"nbf": True},
        {"nbf": float("inf")},
        {"iat": True},
        {"iat": float("nan")},
    ):
        with pytest.raises(oidc.InvalidIdTokenError):
            await _validate(_sign(_claims(**overrides), key=rsa_key), jwks)

    # Optional iat is the current documented decision (iat is not required).
    # The shared-package review flagged "iat should be required" as a
    # migration follow-up; this matrix pins today's behavior and does not
    # change it.
    claims = await _validate(_sign(_claims(iat=DROP), key=rsa_key), jwks)
    assert claims["sub"] == "user-123"


# ------------------------------------------------------ G8 state cookie body


def _signed_state_body(body: bytes, secret: bytes) -> str:
    signature = hmac.new(secret, body, hashlib.sha256).hexdigest()
    return f"{_b64url(body)}.{signature}"


def test_state_cookie_body_validation() -> None:
    secret = b"k" * 32

    assert (
        oidc.decode_state_cookie(_signed_state_body(b"not-json", secret), secret, now=NOW) is None
    )
    assert (
        oidc.decode_state_cookie(_signed_state_body(b'{"exp": 1.5}', secret), secret, now=NOW)
        is None
    )

    decoded = oidc.decode_state_cookie(
        _signed_state_body(json.dumps({"exp": int(NOW) + 300, "state": "ok"}).encode(), secret),
        secret,
        now=NOW,
    )
    assert decoded is not None
    assert decoded["state"] == "ok"


# ------------------------------------------------------- G9 state key IO error


def test_state_key_directory_path_is_coded_error(tmp_path: Path) -> None:
    oidc.clear_state_key_cache()
    expected_path = oidc.state_key_path(tmp_path)
    expected_path.mkdir()
    try:
        with pytest.raises(oidc.OidcStateKeyError) as caught:
            oidc.load_or_create_state_key_file(tmp_path)
    finally:
        oidc.clear_state_key_cache()

    message = str(caught.value)
    assert str(expected_path) in message
    # The message names the path only, never key material.
    assert re.search(r"[0-9a-f]{32,}", message) is None
    assert expected_path.is_dir()


# --------------------------------------------------- G10 exchange code form


async def test_exchange_code_omits_non_string_client_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _install_http(monkeypatch, post_payload={"id_token": "it"})

    token = await oidc.exchange_code(
        _doc(),
        code="code-1",
        code_verifier="verifier-1",
        redirect_uri="https://app.example.test/callback",
        client_id=CLIENT_ID,
        client_secret=None,  # type: ignore[arg-type] - omitted, never posted as "None"
    )

    assert token == {"id_token": "it"}
    _, form = client.post_calls[0]
    assert form is not None
    assert "client_secret" not in form
    assert form["grant_type"] == "authorization_code"
    assert form["code"] == "code-1"
    assert form["code_verifier"] == "verifier-1"


# ------------------------------------------------- G11 discovery normalization


async def test_discovery_normalizes_issuer_and_optional_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_http(monkeypatch, _metadata(issuer=ISSUER + "/"))
    doc = await oidc.fetch_discovery(ISSUER)
    assert doc.issuer == ISSUER

    _install_http(monkeypatch, _metadata(userinfo_endpoint=123))
    doc = await oidc.fetch_discovery(ISSUER)
    assert doc.userinfo_endpoint is None

    _install_http(monkeypatch, _metadata(userinfo_endpoint=f"  {ISSUER}/ui  "))
    doc = await oidc.fetch_discovery(ISSUER)
    assert doc.userinfo_endpoint == f"{ISSUER}/ui"


# ------------------------------------------------------- G12 userinfo payload


async def test_userinfo_non_object_json_is_coded(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_http(monkeypatch, ["not", "object"])

    with pytest.raises(oidc.OidcTokenError, match="non-object"):
        await oidc.fetch_userinfo(_doc(), "access-token")
