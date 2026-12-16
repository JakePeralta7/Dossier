"""Framework-free OpenID Connect authorization-code client primitives.

Pure protocol and state-cookie helpers for Dossier's optional OIDC auth
gate. No FastAPI, SQLAlchemy or settings imports live here: callers pass
the configured values, a clock instant and (in tests) an HTTP seam.

Security posture (mirrors the Dispatch OIDC client):

- Discovery is fetched from the configured issuer and its issuer must
  match the configuration before any endpoint is trusted.
- PKCE is always S256; a state cookie binds the callback to the browser
  that started the flow (HMAC-SHA256, 5-minute expiry, non-ASCII
  signature guard and constant-time compare).
- id_tokens are verified against the issuer JWKS with an RS256-family
  algorithm allowlist, then iss/aud/azp/exp/nbf/iat/sub/nonce are checked
  with a 60-second clock-skew leeway.
- userinfo is merged only when advertised, fails closed on fetch or
  subject mismatch, never overrides validated id_token claims and never
  backfills the ``groups`` claim (allowed groups come from the
  validated id_token only).
- The state-cookie HMAC key is a random 32-byte file under ``config_dir``
  created atomically with mode 0600; key material is never logged.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from joserfc import jwt as jose_jwt
from joserfc.errors import JoseError
from joserfc.jwk import KeySet

if TYPE_CHECKING:
    import httpx

OIDC_STATE_COOKIE = "dossier_oidc_state"
STATE_MAX_AGE_SECONDS = 300
SCOPES = "openid profile email"
ALLOWED_ID_TOKEN_ALGS = frozenset({"RS256", "RS384", "RS512"})
ID_TOKEN_LEEWAY_SECONDS = 60.0
_HTTP_TIMEOUT_SECONDS = 10.0

STATE_KEY_FILENAME = "oidc_state.key"
STATE_KEY_BYTES = 32
# Domain separation: the on-disk random key and the HMAC key used for
# state cookies are distinct byte strings.
_STATE_KEY_LABEL = b"dossier-oidc-state-key-v1\x00"


class OidcError(Exception):
    """The provider exchange or validation failed; fail closed."""


class OidcDiscoveryError(OidcError):
    """The discovery document could not be fetched or trusted."""


class OidcTokenError(OidcError):
    """The token/userinfo exchange failed."""


class InvalidIdTokenError(OidcError):
    """An id_token failed signature or claims validation."""


class OidcStateKeyError(OidcError):
    """The persisted state-cookie signing key could not be read or created."""


@dataclass(frozen=True)
class OidcDiscoveryDoc:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    userinfo_endpoint: str | None
    metadata: dict[str, Any]


# --------------------------------------------------------------- state key file

_state_key_cache: dict[Path, bytes] = {}
_state_key_cache_lock = threading.Lock()


def state_key_path(config_dir: Path | str) -> Path:
    """The persisted state-cookie signing key path under ``config_dir``."""

    return Path(config_dir) / STATE_KEY_FILENAME


def derive_state_cookie_key(raw_key: bytes) -> bytes:
    """Derive the HMAC key from the persisted 32-byte random key."""

    if len(raw_key) != STATE_KEY_BYTES:
        raise OidcStateKeyError(f"OIDC state key must contain exactly {STATE_KEY_BYTES} bytes")
    return hashlib.sha256(_STATE_KEY_LABEL + raw_key).digest()


def _read_state_key_file(path: Path) -> bytes:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise
    except OSError:
        raise OidcStateKeyError(f"cannot read OIDC state key file {path}") from None
    if len(raw) != STATE_KEY_BYTES:
        raise OidcStateKeyError(
            f"OIDC state key file {path} must contain exactly {STATE_KEY_BYTES} bytes"
        )
    return raw


def load_or_create_state_key_file(config_dir: Path | str) -> bytes:
    """Read ``<config_dir>/oidc_state.key``, creating it once atomically.

    The parent directory must already exist (the config volume is mounted
    there); a missing parent is an error rather than a silent mkdir. Creation
    uses ``O_CREAT | O_EXCL`` with mode 0600, so two concurrent first boots
    cannot replace each other's key: the loser reads the winner's file.
    Error messages name the path only, never key material.
    """

    path = state_key_path(config_dir)
    if not path.parent.is_dir():
        raise OidcStateKeyError(f"OIDC state key directory {path.parent} does not exist")
    try:
        return _read_state_key_file(path)
    except FileNotFoundError:
        pass
    fresh = secrets.token_bytes(STATE_KEY_BYTES)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another process/thread won the first-boot race; use its key.
        return _read_state_key_file(path)
    except OSError:
        raise OidcStateKeyError(f"cannot create OIDC state key file {path}") from None
    try:
        if os.name == "posix":
            # O_CREAT mode is masked by umask; pin the owner-only mode.
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(fresh)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise OidcStateKeyError(f"cannot write OIDC state key file {path}") from None
    return fresh


def state_cookie_key(config_dir: Path | str) -> bytes:
    """Process-cached derived HMAC key for ``<config_dir>/oidc_state.key``.

    The cache is read-once per resolved config dir: changing or replacing
    the file underneath a running process is deliberately ignored until the
    process restarts (state cookies live at most 5 minutes, and a restart
    cheaply re-reads the persisted key). Concurrent callers race safely via
    O_EXCL and converge on the same key.
    """

    path = state_key_path(config_dir).resolve()
    with _state_key_cache_lock:
        cached = _state_key_cache.get(path)
    if cached is not None:
        return cached
    raw = load_or_create_state_key_file(path.parent)
    derived = derive_state_cookie_key(raw)
    with _state_key_cache_lock:
        return _state_key_cache.setdefault(path, derived)


def clear_state_key_cache() -> None:
    """Drop the process-local key cache (tests and key-rotation restarts)."""

    with _state_key_cache_lock:
        _state_key_cache.clear()


# ------------------------------------------------------------------ OIDC client


def _require_http(error: type[OidcError]) -> Any:
    """Import httpx lazily, or raise the caller's coded OidcError.

    httpx is a declared runtime dependency so shipped --no-dev images carry
    it; the lazy import keeps partial/broken installs failing closed with a
    coded provider error instead of a boot crash.
    """

    try:
        import httpx
    except ImportError as exc:
        raise error("OIDC provider calls need httpx, absent in this deployment") from exc
    return httpx


def _make_http_client() -> httpx.AsyncClient:
    """Build the provider HTTP client (test seam: monkeypatched in tests)."""

    return _require_http(OidcError).AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def new_pkce_pair() -> tuple[str, str]:
    """A PKCE (verifier, S256 challenge) pair."""

    verifier = _b64url(secrets.token_bytes(32))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def encode_state_cookie(payload: Mapping[str, str], secret: bytes, *, now: float) -> str:
    """Sign a state-cookie payload ({state, verifier, nonce, next}) with exp."""

    body: dict[str, Any] = {**payload, "exp": int(now) + STATE_MAX_AGE_SECONDS}
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    signature = hmac.new(secret, raw, hashlib.sha256).hexdigest()
    return f"{_b64url(raw)}.{signature}"


def decode_state_cookie(value: str, secret: bytes, *, now: float) -> dict[str, Any] | None:
    """Verify signature and expiry; None for any malformed/expired cookie."""

    if not isinstance(value, str):
        return None
    encoded, separator, signature = value.partition(".")
    if not separator or not encoded or not signature:
        return None
    try:
        raw = _b64url_decode(encoded)
    except ValueError, binascii.Error:
        return None
    expected = hmac.new(secret, raw, hashlib.sha256).hexdigest()
    # Non-ASCII signature: coded rejection (None -> caller's 400), not the
    # TypeError compare_digest raises on non-ASCII str. Expected hex is
    # always ASCII, so the constant-time compare runs for legitimate input.
    if not signature.isascii() or not hmac.compare_digest(signature, expected):
        return None
    try:
        body: Any = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    exp = body.get("exp")
    if not isinstance(exp, int) or isinstance(exp, bool) or now >= exp:
        return None
    return body


async def _get_json(
    url: str,
    error: type[OidcError],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """GET url as a JSON object, or raise the given OidcError subclass."""

    http = _require_http(error)
    try:
        async with _make_http_client() as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            parsed: Any = response.json()
    except (http.HTTPError, ValueError) as exc:
        raise error(f"request to {url} failed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise error(f"non-object JSON from {url}")
    return parsed


async def fetch_discovery(issuer_url: str) -> OidcDiscoveryDoc:
    """Fetch and issuer-validate the discovery document."""

    issuer = issuer_url.strip().rstrip("/")
    if not issuer:
        raise OidcDiscoveryError("OIDC issuer URL is blank")
    url = f"{issuer}/.well-known/openid-configuration"
    metadata = await _get_json(url, OidcDiscoveryError)
    doc_issuer = metadata.get("issuer")
    if (
        not isinstance(doc_issuer, str)
        or not doc_issuer.strip().rstrip("/")
        or doc_issuer.strip().rstrip("/") != issuer
    ):
        raise OidcDiscoveryError("discovery issuer does not match the configured issuer")
    endpoints: dict[str, str] = {}
    for key in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise OidcDiscoveryError(f"discovery document is missing {key}")
        endpoints[key] = value
    userinfo = metadata.get("userinfo_endpoint")
    supported = metadata.get("id_token_signing_alg_values_supported")
    if isinstance(supported, list) and not any(
        isinstance(alg, str) and alg in ALLOWED_ID_TOKEN_ALGS for alg in supported
    ):
        raise OidcDiscoveryError("discovery offers no allowed id_token signing algorithm")
    return OidcDiscoveryDoc(
        issuer=doc_issuer.strip().rstrip("/"),
        authorization_endpoint=endpoints["authorization_endpoint"],
        token_endpoint=endpoints["token_endpoint"],
        jwks_uri=endpoints["jwks_uri"],
        userinfo_endpoint=(
            userinfo.strip() if isinstance(userinfo, str) and userinfo.strip() else None
        ),
        metadata=metadata,
    )


def build_authorize_url(
    doc: OidcDiscoveryDoc,
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    nonce: str,
    challenge: str,
) -> str:
    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPES,
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    return f"{doc.authorization_endpoint}?{urlencode(params)}"


async def exchange_code(
    doc: OidcDiscoveryDoc,
    *,
    code: str,
    code_verifier: str,
    redirect_uri: str,
    client_id: str,
    client_secret: str,
) -> dict[str, Any]:
    """Exchange the authorization code (client secret stays server-side)."""

    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": code_verifier,
    }
    if isinstance(client_secret, str) and client_secret:
        form["client_secret"] = client_secret
    http = _require_http(OidcTokenError)
    try:
        async with _make_http_client() as client:
            response = await client.post(doc.token_endpoint, data=form)
            response.raise_for_status()
            parsed: Any = response.json()
    except (http.HTTPError, ValueError) as exc:
        raise OidcTokenError(f"token exchange failed: {exc}") from exc
    if not isinstance(parsed, dict) or parsed.get("error"):
        raise OidcTokenError("token endpoint returned an error response")
    return parsed


async def fetch_jwks(doc: OidcDiscoveryDoc) -> dict[str, Any]:
    """Fetch the issuer JWKS document named by discovery."""

    jwks = await _get_json(doc.jwks_uri, OidcTokenError)
    keys = jwks.get("keys")
    if not isinstance(keys, list) or not keys:
        raise OidcTokenError("JWKS document has no keys")
    return jwks


async def fetch_userinfo(doc: OidcDiscoveryDoc, access_token: str) -> dict[str, Any]:
    """Fetch userinfo claims with the access token (display data only)."""

    if doc.userinfo_endpoint is None:
        raise OidcTokenError("provider has no userinfo endpoint")
    if not isinstance(access_token, str) or not access_token:
        raise OidcTokenError("userinfo request needs an access token")
    return await _get_json(
        doc.userinfo_endpoint,
        OidcTokenError,
        headers={"Authorization": f"Bearer {access_token}"},
    )


def _numeric_claim(claims: Mapping[str, Any], name: str, *, required: bool) -> float | None:
    if name not in claims:
        if required:
            raise InvalidIdTokenError(f"id_token has no {name} claim")
        return None
    value = claims[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidIdTokenError(f"id_token {name} claim is not numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise InvalidIdTokenError(f"id_token {name} claim is not finite")
    return numeric


async def validate_id_token(
    token: str,
    doc: OidcDiscoveryDoc,
    *,
    nonce: str,
    client_id: str,
    now: float,
    leeway: float = ID_TOKEN_LEEWAY_SECONDS,
    jwks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify signature (JWKS, RS256-family) and claims; return the claims.

    ``now`` is injected (epoch seconds) so tests need no wall-clock sleeps;
    the default 60s leeway absorbs ordinary issuer/client clock skew. When
    ``jwks`` is omitted the issuer JWKS is fetched from discovery.
    """

    if not isinstance(token, str):
        raise InvalidIdTokenError("malformed id_token")
    header_segment, separator, _rest = token.partition(".")
    if not separator or not header_segment:
        raise InvalidIdTokenError("malformed id_token")
    try:
        header: Any = json.loads(_b64url_decode(header_segment))
    except (ValueError, binascii.Error) as exc:
        raise InvalidIdTokenError("malformed id_token header") from exc
    if not isinstance(header, dict):
        raise InvalidIdTokenError("malformed id_token header")
    alg = header.get("alg")
    if not isinstance(alg, str) or alg not in ALLOWED_ID_TOKEN_ALGS:
        raise InvalidIdTokenError("id_token algorithm is not allowed")
    if not isinstance(client_id, str) or not client_id:
        raise InvalidIdTokenError("id_token audience mismatch")
    if jwks is None:
        jwks = await fetch_jwks(doc)
    try:
        key_set = KeySet.import_key_set(dict(jwks))  # type: ignore[arg-type]
        decoded = jose_jwt.decode(token, key_set, algorithms=sorted(ALLOWED_ID_TOKEN_ALGS))
    except (JoseError, ValueError, TypeError, KeyError) as exc:
        raise InvalidIdTokenError(f"id_token signature verification failed: {exc}") from exc
    claims: dict[str, Any] = dict(decoded.claims)

    iss = claims.get("iss")
    if (
        not isinstance(iss, str)
        or not iss.strip()
        or iss.strip().rstrip("/") != doc.issuer.rstrip("/")
    ):
        raise InvalidIdTokenError("id_token issuer mismatch")
    aud = claims.get("aud")
    if isinstance(aud, str):
        audiences = [aud]
    elif isinstance(aud, list) and all(isinstance(item, str) for item in aud):
        audiences = list(aud)
    else:
        raise InvalidIdTokenError("id_token has no usable aud claim")
    if client_id not in audiences:
        raise InvalidIdTokenError("id_token audience mismatch")
    # OIDC Core 3.1.3.7: with multiple audiences, or whenever an azp
    # claim is present, the authorized presenter must be this client.
    if (len(audiences) > 1 or "azp" in claims) and claims.get("azp") != client_id:
        raise InvalidIdTokenError("id_token azp mismatch")
    exp = _numeric_claim(claims, "exp", required=True)
    if exp is None or now > exp + leeway:
        raise InvalidIdTokenError("id_token is expired or has no exp")
    nbf = _numeric_claim(claims, "nbf", required=False)
    if nbf is not None and now + leeway < nbf:
        raise InvalidIdTokenError("id_token is not yet valid")
    iat = _numeric_claim(claims, "iat", required=False)
    if iat is not None and iat > now + leeway:
        raise InvalidIdTokenError("id_token was issued in the future")
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise InvalidIdTokenError("id_token has no subject")
    nonce_claim = claims.get("nonce")
    # isascii() guards: a non-ASCII nonce claim (attacker/issuer-shaped
    # input) must fail closed as InvalidIdTokenError (caller's 502), never
    # raise compare_digest's TypeError into a 500. Our own nonce is
    # token_urlsafe ASCII, so the constant-time path is unchanged.
    if (
        not isinstance(nonce, str)
        or not nonce
        or not nonce.isascii()
        or not isinstance(nonce_claim, str)
        or not nonce_claim.isascii()
        or not hmac.compare_digest(nonce_claim, nonce)
    ):
        raise InvalidIdTokenError("id_token nonce mismatch")
    return claims


def merge_userinfo_claims(
    id_token_claims: Mapping[str, Any], userinfo: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge userinfo over validated id_token claims, fail-closed.

    The userinfo subject must be present and equal the id_token subject.
    Existing id_token claims always win (userinfo never overrides validated
    token claims), and ``groups`` is never taken from userinfo: allowed
    groups are evaluated from the validated id_token only.
    """

    id_sub = id_token_claims.get("sub")
    userinfo_sub = userinfo.get("sub")
    if (
        not isinstance(id_sub, str)
        or not id_sub
        or not isinstance(userinfo_sub, str)
        or not userinfo_sub
        or userinfo_sub != id_sub
    ):
        raise OidcTokenError("userinfo subject does not match id_token subject")
    merged: dict[str, Any] = dict(id_token_claims)
    for key, value in userinfo.items():
        if key == "groups":
            continue
        merged.setdefault(key, value)
    return merged


async def merge_userinfo(
    doc: OidcDiscoveryDoc,
    claims: Mapping[str, Any],
    *,
    access_token: str | None,
) -> dict[str, Any]:
    """Fetch userinfo when advertised and merge it fail-closed.

    A provider without a userinfo endpoint returns the id_token claims
    unchanged. When the endpoint is advertised, a missing access token, a
    failed fetch or a subject mismatch raises OidcTokenError.
    """

    if doc.userinfo_endpoint is None:
        return dict(claims)
    if not isinstance(access_token, str) or not access_token:
        raise OidcTokenError("userinfo endpoint advertised but token has no access_token")
    userinfo = await fetch_userinfo(doc, access_token)
    return merge_userinfo_claims(claims, userinfo)


def groups_allowed(claims: Mapping[str, Any], allowed: Iterable[str] | None) -> bool:
    """Whether ``claims`` satisfies the configured allowed-group gate.

    An empty/blank allowlist permits any authenticated subject. Otherwise
    the id_token's own ``groups`` claim must be a list of strings and
    intersect the allowlist; any other shape (missing, string, dict, list
    containing non-strings) counts as no groups and is denied.
    """

    required = {
        group.strip() for group in (allowed or ()) if isinstance(group, str) and group.strip()
    }
    if not required:
        return True
    raw_groups = claims.get("groups")
    if not isinstance(raw_groups, list) or not all(isinstance(group, str) for group in raw_groups):
        return False
    return bool(required & set(raw_groups))
