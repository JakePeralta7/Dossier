# Authentication and API access

Dossier ships an optional OpenID Connect authorization-code + PKCE gate. It is
**disabled by default**: with OIDC disabled the gate is a complete pass-through
(no cookies, headers or route changes) and the LAN-direct posture
([infra.md](infra.md#published-bind-dd1)) is unchanged. Enable it to harden an
instance that will be reached by untrusted clients; it is not a substitute for
network controls.

Auth settings are **UI-owned** (Settings > Authentication, or `PUT /api/settings`)
and stored in PostgreSQL; the client secret is write-only and encrypted with
`DOSSIER_SETTINGS_KEY`. The legacy `DOSSIER_OIDC_*`/`DOSSIER_COOKIE_SECURE` env
vars are one-time import sources only.

| Setting | Default | Meaning |
|---|---|---|
| OIDC enabled | off | Enables the OIDC auth gate. Off = unchanged unauthenticated LAN behavior (DD1). |
| Issuer URL | empty | Provider issuer URL; discovery is fetched at `<issuer>/.well-known/openid-configuration` and its `issuer` must match exactly. Required when enabled. |
| Client ID | empty | OIDC client id. Required when enabled. |
| Client secret | not set | Optional confidential-client secret; not needed for public PKCE clients. Write-only: leave blank to keep, type to replace, Clear to remove. Never returned or logged. |
| Redirect URI | empty | Exact callback URL registered with the provider, e.g. `https://dossier.example.test/api/auth/oidc/callback`. Required when enabled. |
| Allowed groups | empty | Comma-separated allowed groups, evaluated from the validated id_token's `groups` claim only. Blank permits any authenticated subject. |
| Secure cookies | off | On always sets the `Secure` flag on auth cookies; off sets it only when the request scheme is `https`. Enable behind a TLS-terminating reverse proxy. |

The settings API and UI require a non-blank issuer URL, client id and redirect
URI before OIDC can be enabled (and while it stays enabled); the secret is
optional. A misconfigured stored auth (legacy import or direct database write)
**fails closed**: protected API routes answer 503 `auth_misconfigured`
(WebSockets close 1008 before accept), the session probe answers 200 with
`auth_enabled: true, authenticated: false`, login answers 503, and the startup
warning names only the missing setting names. Because the gate also covers
`/api/settings`, recovery from that state is done in PostgreSQL
(`settings_values`: disable OIDC or fill the missing values, then bump
`settings_state.revision`; the live refresh applies it without restart).

Endpoints and behavior:

- `GET /api/auth/session` returns `{auth_enabled, authenticated, user, csrf_token}`
  (public probe).
- `GET /api/auth/oidc/login?next=<local path>` redirects to the issuer with PKCE S256 and a
  signed 5-minute `dossier_oidc_state` cookie. `next` must be an absolute local path;
  anything else becomes `/`.
- `GET /api/auth/oidc/callback` clears the state cookie, exchanges the code, validates the
  id_token against the issuer JWKS (RS256/RS384/RS512 allowlist; iss/aud/azp/exp/nbf/iat/sub/
  nonce), enforces allowed groups from the validated id_token, merges userinfo fail-closed
  only when advertised, sets the `dossier_session` cookie and redirects to the validated
  `next`. Errors use the house `{code, detail}` envelope: 400 `oidc_invalid_state`,
  401 `oidc_invalid_token`, 403 `oidc_group_denied`, 502 `oidc_discovery_failed` or
  `oidc_unavailable`, 503 `auth_unavailable`; a disabled auth surface answers 404
  `oidc_not_configured`.
- `POST /api/auth/logout` deletes the local session and clears the cookie (204); it is
  local-only and does not end the provider session.
- When enabled, all `/api/*` routes except health, readiness, the auth session/login/callback
  routes and `/api/setup/*` require a valid session (401 `auth_required`), and mutating
  `POST`/`PUT`/`PATCH`/`DELETE` requests require `X-CSRF-Token` matching the session
  (403 `csrf_invalid`). `/ws/*` closes invalid or missing sessions with 1008 before
  accept. Static/SPA paths stay public; the SPA shows a sign-in screen when auth is enabled
  and unauthenticated, and the signed-in identity with Logout in the shell.
- Sessions live in Postgres (`auth_sessions`, sha256 token hash only, 12 h idle / 7 d
  absolute, 60 s touch throttle); users are auto-provisioned by immutable
  `(issuer, subject)` into `auth_users` with full application access. There are no local
  passwords and no per-user roles in this phase. Migration `0024` adds both tables.
- The state-cookie HMAC key is generated on first login/callback need at
  `<config_dir>/oidc_state.key` (32 random bytes, mode 0600, atomic create) on the config
  volume. Back it up with the config volume; losing it only invalidates in-flight 5-minute
  state cookies.

## API access tokens and the public `/api/v1` contract

When OIDC is enabled, a signed-in user can mint `dos_` API tokens in **Settings > API
access tokens** (or `POST /api/auth/tokens` with the session CSRF header) for scripts, clients
and MCP servers. Tokens are shown once, stored only as a SHA-256 hash, scoped `read` or
`write` (write implies read), and always expire: 90 days by default, 365 maximum. Send one as
`Authorization: Bearer dos_...`.

- A present invalid, expired or revoked bearer answers the uniform 401 and **never** falls
  back to the session cookie; CSRF is waived only for a bearer validated against the database.
- Tokens are refused (403) on settings, setup, token management, OIDC login/callback and
  logout, and editor capability routes. A read token can read all show data - Dossier has no
  per-user roles or data isolation.
- Token management is session-only (`GET/POST /api/auth/tokens`,
  `DELETE /api/auth/tokens/{token_id}`): a token can never list, mint or revoke tokens. Revocation
  is immediate.
- With OIDC disabled, a bearer header is ignored (the DD1 pass-through) and the token routes
  answer 404. `/ws/jobs` stays cookie-only; programmatic clients poll `GET /api/jobs`.

The versioned programmatic surface is the additive `/api/v1` allowlist documented by the
committed public contract [../contracts/openapi-v1.json](../contracts/openapi-v1.json);
existing UI/session routes stay under `/api`. The contract excludes settings, auth, setup,
token management, editor sessions, multipart uploads, binary downloads and WebSockets, and
declares `bearerAuth`/`cookieAuth`. Regenerate it with
`uv run python tools/export_public_api.py` (CI checks `--check`).

A standalone Python client for this API lives in
[clients/python](../clients/python/README.md) (`dossier-client`, its own uv project and
CI job). It is not installed with the server and is not a workspace member.

A standalone stdio MCP server for the same API lives in
[mcp/dossier-mcp](../mcp/dossier-mcp/README.md) (`dossier-mcp`, its own uv project and
CI job, read-only by default and wrapping `dossier-client`). It is not installed with
the server and is not a workspace member either.

See [architecture.md](architecture.md#dd3---optional-oidc-auth-gate-default-off-2026-12-16),
[DD4](architecture.md#dd4---scoped-api-tokens-and-the-public-apiv1-contract-2026-12-20) and
[infra.md](infra.md#authentication-optional-oidc) for the design and operator
notes. The shared program contract is hub ADR 0022
(`docs/decisions/0022-api-token-client-mcp-program.md` in the ecosystem hub).
