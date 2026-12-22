# Dossier

The workshop where a show's roster is built: ingest the masters, detect the faces and voices, let
a human map them, measure the result, and only then fine-tune.

Dossier is a self-hosted FastAPI + Postgres/pgvector + Valkey service with a React SPA built into
the API image. It produces a seeded roster, calibrated thresholds, and ONNX weights for
[Pensieve](https://github.com/JakePeralta7/Pensieve). It also serves the FilmCraft browser
editor at `/editor/` and runs FilmCraft CLI build jobs; see
[docs/infra.md](docs/infra.md#filmcraft-editor-served-by-the-api).

## Run

> **Warning — LAN-direct bind, no per-user authentication by default.** The `api` port
> defaults to a LAN-direct bind (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1): any device that can
> reach the host on the LAN (or VPN) can reach the app, and Dossier has no per-user
> authentication unless you enable the optional OIDC gate (off by default, so the current
> LAN behavior is unchanged; see [Authentication (optional OIDC)](#authentication-optional-oidc)).
> Treat the LAN as the trust boundary and do not port-forward this bind. To publish on the
> host's loopback only instead, set `API_BIND_HOST=127.0.0.1` before bringing the stack up:
>
> ```bash
> API_BIND_HOST=127.0.0.1 docker compose up -d   # PowerShell: $env:API_BIND_HOST='127.0.0.1'
> ```
>
> See [docs/infra.md (Published bind (DD1))](docs/infra.md#published-bind-dd1).

There is no env file. Create the Postgres password secret and a settings encryption key,
bring the stack up, and the API boots in first-run setup mode; the standalone `/setup` page
collects the S3 settings (endpoint, bucket, region, addressing style and the key pair) and
stores them in PostgreSQL:

```bash
mkdir -p secrets
printf '%s' 'devpassword' > secrets/postgres_password   # any strong value; keep mode 600
chmod 600 secrets/postgres_password
export DOSSIER_SETTINGS_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.dev.yaml up --build
# PowerShell: $env:DOSSIER_SETTINGS_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
```

`DOSSIER_SETTINGS_KEY` (>= 32 characters) encrypts UI-managed secrets at rest in
PostgreSQL. Keep it with your database backup: losing it makes the stored S3/OIDC secrets
unreadable, and rotating it means re-entering them in Settings.

Then open <http://localhost:8000> (every route redirects to `/setup` until setup completes)
and retrieve the per-boot setup token from the API logs (it is minted in memory at boot and
logged once; it dies with the process, and restarting the API mints and logs a new one):

```bash
docker compose logs api   # find the setup_token=<token> line from this boot
```

Enter the token plus your S3 endpoint/bucket/region/addressing and access keys in the wizard
and complete setup. Values are stored in PostgreSQL (`settings_values`,
`settings_secrets` encrypted) — never as environment values and never committed anywhere.
`postgres` reads `secrets/postgres_password` (gitignored) on first init and the API and
workers receive it as a Compose file secret. Changing it later does not change an
already-initialized database password; use `ALTER ROLE`.

- UI: <http://localhost:8000/ui/> (redirects to `/setup` until setup completes)
- Health: <http://localhost:8000/health> (always 200, including during setup)
- Readiness: <http://localhost:8000/readyz> (503 with canonical `{status, checks}` plus
  legacy `setup_complete: false` until setup completes; afterwards also 503 until the live
  S3 config is configured, then the
  Postgres/Valkey dependency checks)

Configuration has two classes:

- **Bootstrap (env-only, never editable in the UI):** Postgres DSN/password file, Valkey
  URL, `DOSSIER_SETTINGS_KEY`, DB pool knobs, per-worker queue/concurrency and the editor
  capability secret. These reach containers through Compose's `x-app-env` anchor; see
  [docs/infra.md](docs/infra.md#configuration).
- **Runtime settings (UI-owned):** S3, OIDC, matching thresholds, ASR/backends, model and
  data paths, limits, retention, queue tuning, cookie security and trusted hosts. Edit
  them at `/settings` (or through `/api/settings`); they persist in PostgreSQL. Legacy
  `DOSSIER_*` env vars and `settings.json` are imported once and then ignored.

The Settings page is registry-driven: the API returns sections → groups → fields with
stable section/group anchors, advanced flags and code defaults. Groups are accessible
disclosures (advanced groups start collapsed; a conditional group names its mode and
opens when it is active; unsaved edits, errors, pending restarts and hash deep links
auto-open them until you collapse one yourself). Save and Discard both cover the whole
page, and secrets use draft keep/replace/clear semantics saved with the form; an unsaved
draft is guarded on unload. Error-summary links reveal a collapsed group before focusing
the field.

| Bootstrap variable | Purpose |
|---|---|
| `DOSSIER_ENV` | `dev`/`prod` startup checks |
| `DOSSIER_DATABASE_URL`, `DOSSIER_DATABASE_PASSWORD_FILE` | PostgreSQL DSN + file secret |
| `DOSSIER_VALKEY_URL` | Valkey/Redis connection |
| `DOSSIER_SETTINGS_KEY` | Encrypts stored secrets (back it up) |
| `DOSSIER_CONFIG_DIR` | Legacy state/import directory |
| `DOSSIER_DB_*` | Connection-pool bootstrap |
| `DOSSIER_QUEUE_NAME`, `DOSSIER_WORKER_MAX_JOBS` | Per-worker queue/concurrency wiring |
| `DOSSIER_EDITOR_TOKEN_SECRET` | Editor capability HMAC secret |
| `DOSSIER_RUNS_DIR` | Train-only scratch root |

See [docs/infra.md](docs/infra.md#configuration) for the full bootstrap list and
[docs/storage.md](docs/storage.md#runtime-settings-in-postgresql) for the settings store.

If C: is small, keep Docker's volumes on another drive:

```bash
DOSSIER_DATA_HOST=D:/Dossier \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml up -d --build
```

Episodes are created by uploading files; masters are PUT into the bucket on
ingest, while analysis and labels live in the bucket workspace. See
[docs/storage.md](docs/storage.md).

## Authentication (optional OIDC)

Dossier ships an optional OpenID Connect authorization-code + PKCE gate. It is **disabled by
default**: with OIDC disabled the gate is a complete pass-through (no
cookies, headers or route changes) and the DD1 LAN-direct posture above is unchanged. Enable
it to harden an instance that will be reached by untrusted clients; it is not a substitute
for network controls.

Auth settings are **UI-owned** (Settings > Authentication, or `PUT /api/settings`) and
stored in PostgreSQL; the client secret is write-only and encrypted with
`DOSSIER_SETTINGS_KEY`. The legacy `DOSSIER_OIDC_*`/`DOSSIER_COOKIE_SECURE` env vars are
one-time import sources only.

| Setting | Default | Meaning |
|---|---|---|
| OIDC enabled | off | Enables the OIDC auth gate. Off = unchanged unauthenticated LAN behavior (DD1). |
| Issuer URL | empty | Provider issuer URL; discovery is fetched at `<issuer>/.well-known/openid-configuration` and its `issuer` must match exactly. Required when enabled. |
| Client ID | empty | OIDC client id. Required when enabled. |
| Client secret | not set | Optional confidential-client secret; not needed for public PKCE clients. Write-only: leave blank to keep, type to replace, Clear to remove. Never returned or logged. |
| Redirect URI | empty | Exact callback URL registered with the provider, e.g. `https://dossier.example.test/api/auth/oidc/callback`. Required when enabled. |
| Allowed groups | empty | Comma-separated allowed groups, evaluated from the validated id_token's `groups` claim only. Blank permits any authenticated subject. |
| Secure cookies | off | On always sets the `Secure` flag on auth cookies; off sets it only when the request scheme is `https`. Enable behind a TLS-terminating reverse proxy. |

The settings API and UI require a non-blank issuer URL, client id and redirect URI before
OIDC can be enabled (and while it stays enabled); the secret is optional. A misconfigured
stored auth (legacy import or direct database write) **fails closed**: protected API routes
answer 503 `auth_misconfigured` (WebSockets close 1008 before accept), the session probe
answers 200 with `auth_enabled: true, authenticated: false`, login answers 503, and the
startup warning names only the missing setting names. Because the gate also covers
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

### API access tokens and the public `/api/v1` contract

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
committed public contract [docs/api/public-v1.openapi.json](docs/api/public-v1.openapi.json);
existing UI/session routes stay under `/api`. The contract excludes settings, auth, setup,
token management, editor sessions, multipart uploads, binary downloads and WebSockets, and
declares `bearerAuth`/`cookieAuth`. Regenerate it with
`uv run python tools/export_public_api.py` (CI checks `--check`).

A standalone Python client for this API lives in
[clients/python](clients/python/README.md) (`dossier-client`, its own uv project and
CI job). It is not installed with the server and is not a workspace member.

A standalone stdio MCP server for the same API lives in
[mcp/dossier-mcp](mcp/dossier-mcp/README.md) (`dossier-mcp`, its own uv project and
CI job, read-only by default and wrapping `dossier-client`). It is not installed with
the server and is not a workspace member either.

See [docs/architecture.md](docs/architecture.md#dd3---optional-oidc-auth-gate-default-off-2026-12-16),
[DD4](docs/architecture.md#dd4---scoped-api-tokens-and-the-public-apiv1-contract-2026-12-20) and
[docs/infra.md](docs/infra.md#authentication-optional-oidc) for the design and operator
notes. The shared program contract is hub ADR 0022
(`docs/decisions/0022-api-token-client-mcp-program.md` in the ecosystem hub).

## Develop

```bash
uv sync --extra dev
# Host runs need PostgreSQL (settings, secrets and setup state live there) and
# DOSSIER_SETTINGS_KEY (>= 32 chars) to store secrets. They ALWAYS boot in setup
# mode until first-run setup completes; legacy DOSSIER_S3_* env vars alone do
# not complete setup (setup_complete reads the PostgreSQL marker). Complete the
# /setup wizard once, or seed the marker as tests/conftest.py does. Legacy
# <config_dir>/settings.json and secret files are imported once if present.
# See docs/storage.md#first-run-setup-wizard-phase-3b
uv run uvicorn app.main:app --reload --port 8000   # JSON root when no UI build
cd web && pnpm install && pnpm run build           # writes web/dist
DOSSIER_UI_DIR=web/dist uv run uvicorn app.main:app --port 8000
```

Checks: run the command list in [AGENTS.md Verification](AGENTS.md#verification) —
that block is the single source of truth for local checks and mirrors the CI gates; do
not maintain a second copy here.

Tests always run against Postgres (never SQLite): [AGENTS.md Verification](AGENTS.md#verification)
gives the disposable test-database route (the test override publishes Postgres and creates
`dossier_test`; export `DOSSIER_TEST_DATABASE_URL` on the host, or pass it explicitly inside
Compose — app containers do not receive it, and the `tests/conftest.py` default only matches
the default dev password).

## Status

All milestones are implemented end to end:

- **Scaffold and infrastructure** — Compose topology, Docker images, pgvector/Postgres 19,
  Valkey/arq, `/health` and `/readyz`, security headers, SPA mount and CI-style checks.
- **Data foundation** — 22 typed ORM models (22 tables), repositories, UnitOfWork, services,
  registries,
  Alembic revisions (including biometric FK indexes and null-safe job idempotency).
- **Ingest and playback** — bundle discovery, ffprobe, hashing, dedupe, dataset storage, range
  media streaming, multi-track speaker detection, and show/episode pages. Uploaded masters
  are PUT into the bucket at creation.
- **Detection** — YuNet face tracks and thumbnails, per-mic VAD + sherpa diarization,
  ERes2Net voiceprints, Light-ASD scoring, GPU locks, jobs, `/ws/jobs`, and the episode timeline.
- **Speech recognition** — the `transcribe` task produces `analysis/transcript.json` and
  `analysis/captions.srt` (faster-whisper default, Hebrew snapshot for Hebrew shows, sherpa
  fallback; see [docs/models.md](docs/models.md#speech-recognition)).
- **Mapping and labels** — cluster ↔ person ↔ face-track mapping, confirmation, voiceprint
  enrollment, and confirmed-only RTTM/JSON label export. The review page supports inline person
  creation and cluster merges.
- **Evaluation and training** — DER, ID precision/recall/F1, ASD F1/mAP, a train-profile worker,
  vendored Light-ASD and 3D-Speaker recipes, voice threshold calibration, and a metrics page.
- **Editor (FilmCraft)** — browser editor served by the API at `/editor/` on the same origin
  as the SPA, plus a `filmcraft` CLI worker for build jobs on the `edit` queue (see
  [docs/infra.md](docs/infra.md#filmcraft-editor-served-by-the-api)).
- **Pensieve export** — `show.db.seed` (people/seats/mics only), `thresholds.toml`, and weights;
  the seed is verified by importing it with Pensieve.

The automated acceptance suite runs without GPUs or model downloads, with fakes and
synthetic media. Real model paths (YuNet/sherpa/ERes2Net) and a full Compose smoke were also
exercised locally; fine-tuning itself requires the show's dataset, the train image and a GPU.

Read [docs/architecture.md](docs/architecture.md), [docs/infra.md](docs/infra.md),
[docs/storage.md](docs/storage.md), and [docs/data-governance.md](docs/data-governance.md) before
extending the data layer.

## License

MIT. Third-party notices are collected in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md);
model licences (including per-model verified/unverified status) are audited in
[docs/models.md](docs/models.md#license-audit), and the data rules in
[docs/data-governance.md](docs/data-governance.md).
