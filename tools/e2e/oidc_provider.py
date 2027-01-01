"""Minimal OIDC provider for the real-backend E2E journey.

The browser journey must exercise Dossier's real OIDC login route, callback,
token exchange, JWKS validation and session creation without depending on an
external identity provider. This script runs a loopback-only authorization-code
provider with PKCE S256 and RS256 signed id_tokens. It is test tooling only:
the signing key is generated in memory at startup and every login authenticates
the same fixed test operator.

    uv run python tools/e2e/oidc_provider.py --port 41901 --client-id dossier-e2e

Endpoints: ``/.well-known/openid-configuration``, ``/jwks``, ``/authorize``,
``/token`` and ``/health``. No userinfo endpoint is advertised.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from joserfc import jwt
from joserfc.jwk import RSAKey

OPERATOR = {
    "sub": "e2e-operator",
    "email": "e2e.operator@example.test",
    "name": "E2E Operator",
    "preferred_username": "e2e-operator",
}
KEY_ID = "e2e-signing-key"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _s256(verifier: str) -> str:
    return _b64url(hashlib.sha256(verifier.encode("ascii")).digest())


class OidcState:
    """In-memory authorization-code state shared by provider handlers."""

    def __init__(self, *, issuer: str, client_id: str) -> None:
        self.issuer = issuer.rstrip("/")
        self.client_id = client_id
        self.signing_key = RSAKey.generate_key(2048)
        self.lock = threading.Lock()
        self.codes: dict[str, dict[str, str]] = {}

    def discovery(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/authorize",
            "token_endpoint": f"{self.issuer}/token",
            "jwks_uri": f"{self.issuer}/jwks",
            "response_types_supported": ["code"],
            "subject_types_supported": ["public"],
            "id_token_signing_alg_values_supported": ["RS256"],
            "scopes_supported": ["openid", "profile", "email"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
        }

    def jwks(self) -> dict[str, Any]:
        public = self.signing_key.as_dict(private=False)
        public.update({"kid": KEY_ID, "use": "sig", "alg": "RS256"})
        return {"keys": [public]}

    def authorize(self, query: dict[str, list[str]]) -> str:
        def first(name: str) -> str:
            values = query.get(name) or [""]
            return values[0]

        if first("response_type") != "code":
            raise ValueError("response_type must be code")
        if first("client_id") != self.client_id:
            raise ValueError("unknown client_id")
        redirect_uri = first("redirect_uri")
        if not redirect_uri:
            raise ValueError("missing redirect_uri")
        challenge = first("code_challenge")
        if not challenge or first("code_challenge_method") != "S256":
            raise ValueError("PKCE S256 code_challenge is required")
        state = first("state")
        nonce = first("nonce")
        if not state or not nonce:
            raise ValueError("state and nonce are required")
        code = secrets.token_urlsafe(24)
        with self.lock:
            self.codes[code] = {
                "redirect_uri": redirect_uri,
                "client_id": first("client_id"),
                "challenge": challenge,
                "nonce": nonce,
            }
        return f"{redirect_uri}?{urlencode({'code': code, 'state': state})}"

    def token(self, form: dict[str, list[str]]) -> dict[str, Any]:
        def first(name: str) -> str:
            values = form.get(name) or [""]
            return values[0]

        if first("grant_type") != "authorization_code":
            raise ValueError("grant_type must be authorization_code")
        client_id = first("client_id")
        if client_id != self.client_id:
            raise ValueError("unknown client_id")
        code = first("code")
        with self.lock:
            record = self.codes.pop(code, None)
        if record is None:
            raise ValueError("unknown authorization code")
        if first("redirect_uri") != record["redirect_uri"]:
            raise ValueError("redirect_uri mismatch")
        verifier = first("code_verifier")
        if not verifier or _s256(verifier) != record["challenge"]:
            raise ValueError("PKCE verification failed")
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": client_id,
            "azp": client_id,
            "iat": now,
            "exp": now + 300,
            "nonce": record["nonce"],
            **OPERATOR,
        }
        token = jwt.encode(
            {"alg": "RS256", "kid": KEY_ID, "typ": "JWT"},
            claims,
            self.signing_key,
        )
        return {
            "access_token": "e2e-access-token",
            "token_type": "Bearer",
            "expires_in": 3600,
            "id_token": token,
        }


class _Handler(BaseHTTPRequestHandler):
    server_version = "DossierE2EOIDC/1.0"

    @property
    def state(self) -> OidcState:
        return self.server.oidc_state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[oidc] {format % args}", flush=True)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/.well-known/openid-configuration":
            self._send_json(200, self.state.discovery())
            return
        if parsed.path == "/jwks":
            self._send_json(200, self.state.jwks())
            return
        if parsed.path == "/authorize":
            try:
                location = self.state.authorize(query)
            except ValueError as exc:
                self._send_json(400, {"error": "invalid_request", "detail": str(exc)})
                return
            self._send_redirect(location)
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/token":
            self._send_json(404, {"error": "not_found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        form = parse_qs(raw)
        try:
            payload = self.state.token(form)
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_grant", "detail": str(exc)})
            return
        self._send_json(200, payload)


class OidcServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], *, issuer: str, client_id: str) -> None:
        super().__init__(address, _Handler)
        self.oidc_state = OidcState(issuer=issuer, client_id=client_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--issuer", default=None)
    parser.add_argument("--client-id", required=True)
    args = parser.parse_args(argv)
    issuer = args.issuer or f"http://{args.host}:{args.port}"
    server = OidcServer((args.host, args.port), issuer=issuer, client_id=args.client_id)
    print(f"OIDC provider listening on {issuer}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
