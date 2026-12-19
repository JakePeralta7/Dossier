"""OpenID Connect authorization-code client for Dossier's optional auth gate.

Authlib owns the OIDC protocol mechanics: discovery metadata loading, PKCE
S256 challenge derivation, authorization-URL parameter encoding, the token
exchange, JWKS retrieval, JWT/ID-token signature decoding and userinfo.
Dossier keeps only the bits that are app or ecosystem policy: the persisted
HMAC state key and cookie, issuer pinning plus the discovery endpoint and
RS* algorithm allowlist, the pinned claim semantics (nonce/azp/aud/iss/exp),
the groups gate, userinfo merge policy and the coded error classes.

No FastAPI, SQLAlchemy or settings imports live here: callers pass the
configured values, a clock instant and (in tests) an HTTP transport seam.

Security posture:

- Discovery is fetched from the configured issuer and its issuer must
  match the configuration before any endpoint is trusted.
- PKCE is always S256; a state cookie binds the callback to the browser
  that started the flow (HMAC-SHA256, 5-minute expiry, non-ASCII
  signature guard and constant-time compare).
- id_tokens are decoded by Authlib against the issuer JWKS with an
  RS256-family algorithm allowlist, then iss/aud/azp/exp/nbf/iat/sub/nonce
  are checked with Dossier's pinned 60-second clock-skew leeway.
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
import time
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from authlib.integrations.base_client.async_openid import AsyncOpenIDMixin
from authlib.integrations.httpx_client import AsyncOAuth2Client, OAuthError
from authlib.oauth2.rfc6749.parameters import prepare_grant_uri
from authlib.oauth2.rfc7636 import create_s256_code_challenge
from authlib.oidc.core import CodeIDToken, UserInfo
from joserfc.errors import (
    BadSignatureError,
    ClaimError,
    DecodeError,
    ExpiredTokenError,
    InvalidKeyIdError,
    InvalidPayloadError,
    JoseError,
    MissingAlgorithmError,
    UnsupportedAlgorithmError,
)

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

# Authlib's Claims API has no "now" parameter on this path and no issuer
# parameter; validate_id_token injects both for the claims subclass.
_INJECTED_NOW: ContextVar[float | None] = ContextVar("dossier_oidc_now", default=None)
_INJECTED_ISSUER: ContextVar[str | None] = ContextVar("dossier_oidc_issuer", default=None)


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


# ---------------------------------------------------------------- Authlib glue


class _SessionProxy:
    """Non-closing async context manager for Authlib's session protocol."""

    def __init__(self, client: _DossierOidcClient) -> None:
        self._client = client

    async def __aenter__(self) -> _DossierOidcClient:
        return self._client

    async def __aexit__(self, *args: object) -> None:
        return None


class _DossierIdToken(CodeIDToken):
    """Authlib ID-token claims with Dossier's pinned validation semantics.

    Dossier's conformance matrix pins behavior Authlib's defaults do not
    share: ``iat`` is optional, the ``exp`` leeway boundary is inclusive,
    ``azp`` must equal the client whenever it is present (even for a single
    audience), ``nbf``/``iat`` must be numeric when present and the nonce
    compare is constant-time. The JWS decode and key selection above this
    class are Authlib's; this class keeps the documented claim policy.
    """

    ESSENTIAL_CLAIMS: list[str] = []

    def validate(self, now: float | None = None, leeway: float = 0) -> None:
        injected_now = _INJECTED_NOW.get()
        if now is None and injected_now is not None:
            now = injected_now
        if now is None:
            now = time.time()
        issuer = _INJECTED_ISSUER.get() or ""

        iss = self.get("iss")
        if (
            not isinstance(iss, str)
            or not iss.strip()
            or iss.strip().rstrip("/") != issuer.rstrip("/")
        ):
            raise InvalidIdTokenError("id_token issuer mismatch")

        client_id = self.params.get("client_id")
        if not isinstance(client_id, str) or not client_id:
            raise InvalidIdTokenError("id_token audience mismatch")
        aud = self.get("aud")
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
        if (len(audiences) > 1 or "azp" in self) and self.get("azp") != client_id:
            raise InvalidIdTokenError("id_token azp mismatch")

        exp = _numeric_claim(self, "exp", required=True)
        if exp is None or now > exp + leeway:
            raise InvalidIdTokenError("id_token is expired or has no exp")
        nbf = _numeric_claim(self, "nbf", required=False)
        if nbf is not None and now + leeway < nbf:
            raise InvalidIdTokenError("id_token is not yet valid")
        iat = _numeric_claim(self, "iat", required=False)
        if iat is not None and iat > now + leeway:
            raise InvalidIdTokenError("id_token was issued in the future")

        sub = self.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise InvalidIdTokenError("id_token has no subject")

        nonce = self.params.get("nonce")
        nonce_claim = self.get("nonce")
        # isascii() guards: a non-ASCII nonce claim (attacker/issuer-shaped
        # input) must fail closed as InvalidIdTokenError (caller's 502), never
        # raise compare_digest's TypeError into a 500.
        if (
            not isinstance(nonce, str)
            or not nonce
            or not nonce.isascii()
            or not isinstance(nonce_claim, str)
            or not nonce_claim.isascii()
            or not hmac.compare_digest(nonce_claim, nonce)
        ):
            raise InvalidIdTokenError("id_token nonce mismatch")


class _DossierOidcClient(AsyncOpenIDMixin, AsyncOAuth2Client):
    """Authlib async OIDC client fed by app-owned metadata and transport."""

    def __init__(
        self,
        *,
        server_metadata: Mapping[str, Any] | None = None,
        server_metadata_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._server_metadata_url = server_metadata_url
        self.server_metadata: dict[str, Any] = dict(server_metadata or {})
        super().__init__(**kwargs)

    async def load_server_metadata(self) -> dict[str, Any]:
        if self._server_metadata_url and "_loaded_at" not in self.server_metadata:
            resp = await self.request("GET", self._server_metadata_url, withhold_token=True)
            resp.raise_for_status()
            try:
                metadata = resp.json()
            except ValueError as exc:
                raise OidcDiscoveryError(
                    f"request to {self._server_metadata_url} failed: {exc}"
                ) from exc
            if not isinstance(metadata, dict):
                raise OidcDiscoveryError(f"non-object JSON from {self._server_metadata_url}")
            self.server_metadata.update(metadata)
            self.server_metadata["_loaded_at"] = time.time()
        return self.server_metadata

    def _get_session(self) -> _SessionProxy:
        return _SessionProxy(self)

    async def fetch_jwk_set(self, force: bool = False) -> dict[str, Any]:
        # The JWKS for this flow was already fetched by fetch_jwks; an unknown
        # kid fails validation instead of a second network fetch (key rotation
        # is picked up on the next login anyway).
        jwk_set = self.server_metadata.get("jwks")
        if jwk_set is not None:
            return jwk_set
        return await super().fetch_jwk_set(force=force)

    async def userinfo(self, **kwargs: Any) -> UserInfo:
        metadata = await self.load_server_metadata()
        resp = await self.get(metadata["userinfo_endpoint"], **kwargs)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise OidcTokenError(f"non-object JSON from {metadata['userinfo_endpoint']}")
        return UserInfo(data)


def _make_transport() -> httpx.AsyncBaseTransport | None:
    """Provider transport (test seam: monkeypatched to an httpx.MockTransport)."""

    return None


def _make_client(
    *,
    server_metadata: Mapping[str, Any] | None = None,
    server_metadata_url: str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    redirect_uri: str | None = None,
    jwks: Mapping[str, Any] | None = None,
    token: Mapping[str, Any] | None = None,
) -> _DossierOidcClient:
    metadata = dict(server_metadata or {})
    if jwks is not None:
        metadata["jwks"] = dict(jwks)
    return _DossierOidcClient(
        server_metadata=metadata,
        server_metadata_url=server_metadata_url,
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        code_challenge_method="S256",
        token_endpoint_auth_method=("client_secret_post" if client_secret else "none"),
        token=dict(token) if token is not None else None,
        transport=_make_transport(),
        timeout=_HTTP_TIMEOUT_SECONDS,
    )


def _doc_metadata(doc: OidcDiscoveryDoc) -> dict[str, Any]:
    metadata = dict(doc.metadata)
    metadata.update(
        {
            "issuer": doc.issuer,
            "authorization_endpoint": doc.authorization_endpoint,
            "token_endpoint": doc.token_endpoint,
            "jwks_uri": doc.jwks_uri,
        }
    )
    if doc.userinfo_endpoint is not None:
        metadata["userinfo_endpoint"] = doc.userinfo_endpoint
    else:
        metadata.pop("userinfo_endpoint", None)
    return metadata


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def new_pkce_pair() -> tuple[str, str]:
    """A PKCE (verifier, S256 challenge) pair."""

    verifier = _b64url(secrets.token_bytes(32))
    return verifier, create_s256_code_challenge(verifier)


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


async def fetch_discovery(issuer_url: str) -> OidcDiscoveryDoc:
    """Fetch and issuer-validate the discovery document."""

    issuer = issuer_url.strip().rstrip("/")
    if not issuer:
        raise OidcDiscoveryError("OIDC issuer URL is blank")
    url = f"{issuer}/.well-known/openid-configuration"
    try:
        async with _make_client(server_metadata_url=url) as client:
            metadata = await client.load_server_metadata()
    except OidcDiscoveryError:
        raise
    except (httpx.HTTPError, OAuthError, ValueError, TypeError, KeyError) as exc:
        raise OidcDiscoveryError(f"request to {url} failed: {exc}") from exc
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
    """Build the authorization request URL with Authlib's grant encoder."""

    return prepare_grant_uri(
        doc.authorization_endpoint,
        client_id=client_id,
        response_type="code",
        redirect_uri=redirect_uri,
        scope=SCOPES,
        state=state,
        nonce=nonce,
        code_challenge=challenge,
        code_challenge_method="S256",
    )


def _raise_on_token_http_error(response: httpx.Response) -> httpx.Response:
    if response.status_code >= 400:
        response.raise_for_status()
    return response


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

    try:
        async with _make_client(
            server_metadata=_doc_metadata(doc),
            client_id=client_id,
            client_secret=client_secret or None,
            redirect_uri=redirect_uri,
        ) as client:
            client.register_compliance_hook("access_token_response", _raise_on_token_http_error)
            token = await client.fetch_token(
                doc.token_endpoint,
                grant_type="authorization_code",
                code=code,
                code_verifier=code_verifier,
                redirect_uri=redirect_uri,
            )
    except OAuthError as exc:
        raise OidcTokenError("token endpoint returned an error response") from exc
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        raise OidcTokenError(f"token exchange failed: {exc}") from exc
    return dict(token)


async def fetch_jwks(doc: OidcDiscoveryDoc) -> dict[str, Any]:
    """Fetch the issuer JWKS document named by discovery."""

    try:
        async with _make_client(server_metadata=_doc_metadata(doc)) as client:
            jwks = await client.fetch_jwk_set()
    except (httpx.HTTPError, OAuthError, ValueError, TypeError, KeyError) as exc:
        raise OidcTokenError(f"JWKS request failed: {exc}") from exc
    if not isinstance(jwks, Mapping) or not isinstance(jwks.get("keys"), list) or not jwks["keys"]:
        raise OidcTokenError("JWKS document has no keys")
    return dict(jwks)


async def fetch_userinfo(doc: OidcDiscoveryDoc, access_token: str) -> dict[str, Any]:
    """Fetch userinfo claims with the access token (display data only)."""

    if doc.userinfo_endpoint is None:
        raise OidcTokenError("provider has no userinfo endpoint")
    if not isinstance(access_token, str) or not access_token:
        raise OidcTokenError("userinfo request needs an access token")
    try:
        async with _make_client(
            server_metadata=_doc_metadata(doc),
            token={"access_token": access_token, "token_type": "Bearer"},
        ) as client:
            userinfo = await client.userinfo()
    except OidcTokenError:
        raise
    except (httpx.HTTPError, OAuthError, ValueError, TypeError, KeyError) as exc:
        raise OidcTokenError(f"userinfo request failed: {exc}") from exc
    return dict(userinfo)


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


def _check_id_token_header(token: str) -> None:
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


def _as_invalid_id_token(exc: BaseException) -> InvalidIdTokenError:
    if isinstance(exc, InvalidIdTokenError):
        return exc
    if isinstance(exc, ExpiredTokenError):
        return InvalidIdTokenError("id_token is expired or has no exp")
    if isinstance(exc, ClaimError):
        claim = exc.claim
        if claim == "exp":
            return InvalidIdTokenError("id_token is expired or has no exp")
        if claim == "iss":
            return InvalidIdTokenError("id_token issuer mismatch")
        if claim == "aud":
            if "array of StringOrURI" in exc.description:
                return InvalidIdTokenError("id_token has no usable aud claim")
            return InvalidIdTokenError("id_token audience mismatch")
        if claim == "azp":
            return InvalidIdTokenError("id_token azp mismatch")
        if claim == "nbf":
            return InvalidIdTokenError("id_token is not yet valid")
        if claim == "iat":
            return InvalidIdTokenError("id_token was issued in the future")
        if claim == "nonce":
            return InvalidIdTokenError("id_token nonce mismatch")
        if claim == "sub":
            return InvalidIdTokenError("id_token has no subject")
        return InvalidIdTokenError(f"id_token claim rejected: {claim}")
    if isinstance(exc, (DecodeError, InvalidPayloadError)):
        return InvalidIdTokenError(f"malformed id_token: {exc}")
    if isinstance(
        exc,
        (BadSignatureError, InvalidKeyIdError, ValueError, TypeError, KeyError),
    ):
        return InvalidIdTokenError(f"id_token signature verification failed: {exc}")
    if isinstance(exc, (MissingAlgorithmError, UnsupportedAlgorithmError)):
        return InvalidIdTokenError("id_token algorithm is not allowed")
    if isinstance(exc, JoseError):
        return InvalidIdTokenError(f"id_token validation failed: {exc}")
    return InvalidIdTokenError(f"id_token validation failed: {exc}")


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
    """Decode with Authlib (JWKS, RS256-family) and validate claims.

    ``now`` is injected (epoch seconds) so tests need no wall-clock sleeps;
    the default 60s leeway absorbs ordinary issuer/client clock skew. When
    ``jwks`` is omitted the issuer JWKS is fetched from discovery.
    """

    if not isinstance(token, str):
        raise InvalidIdTokenError("malformed id_token")
    if not isinstance(nonce, str) or not nonce or not nonce.isascii():
        raise InvalidIdTokenError("id_token nonce mismatch")
    _check_id_token_header(token)
    if not isinstance(client_id, str) or not client_id:
        raise InvalidIdTokenError("id_token audience mismatch")
    if jwks is None:
        jwks = await fetch_jwks(doc)
    injected_now = _INJECTED_NOW.set(now)
    injected_issuer = _INJECTED_ISSUER.set(doc.issuer)
    try:
        async with _make_client(
            server_metadata=_doc_metadata(doc),
            client_id=client_id,
            jwks=jwks,
        ) as client:
            client.server_metadata["id_token_signing_alg_values_supported"] = sorted(
                ALLOWED_ID_TOKEN_ALGS
            )
            claims = await client.parse_id_token(
                {"id_token": token},
                nonce=nonce,
                claims_cls=_DossierIdToken,
                leeway=leeway,
            )
    except InvalidIdTokenError:
        raise
    except (OAuthError, JoseError, ValueError, TypeError, KeyError) as exc:
        raise _as_invalid_id_token(exc) from exc
    finally:
        _INJECTED_ISSUER.reset(injected_issuer)
        _INJECTED_NOW.reset(injected_now)
    if claims is None:
        raise InvalidIdTokenError("malformed id_token")
    return dict(claims)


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
