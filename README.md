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

There is no env file. Create the Postgres password secret, bring the stack up, and the API
boots in first-run setup mode; the setup wizard collects the S3 settings (endpoint, bucket,
region, addressing style and the key pair) and persists them on the config volume:

```bash
mkdir -p secrets
printf '%s' 'devpassword' > secrets/postgres_password   # any strong value; keep mode 600
chmod 600 secrets/postgres_password
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.dev.yaml up --build
```

Then open <http://localhost:8000> (you land on the wizard) and retrieve the per-boot setup
token from the API logs (it is minted in memory at boot and logged once; it dies with the
process, and restarting the API mints and logs a new one):

```bash
docker compose logs api   # find the setup_token=<token> line from this boot
```

Enter the token plus your S3 endpoint/bucket/region/addressing and access keys in the wizard
and complete setup. The key pair is written mode-600 onto the config volume — never as
environment values and never committed anywhere. `postgres` reads `secrets/postgres_password`
(gitignored) on first init and the API and workers receive it as a Compose file secret.
Changing it later does not change an already-initialized database password; use `ALTER ROLE`.

- UI: <http://localhost:8000/ui/> (the wizard until setup completes)
- Health: <http://localhost:8000/health> (always 200, including during setup)
- Readiness: <http://localhost:8000/readyz> (503 with canonical `{status, checks}` plus
  legacy `setup_complete: false` until setup completes; afterwards also 503 until the live
  S3 config is configured, then the
  Postgres/Valkey dependency checks)

Background knobs (backends, thresholds, pool sizes) are **environment variables**, not a
file: set them in the host shell and Compose interpolates them into `x-app-env` with the
defaults from `app/config.py`, or set them per service in a local Compose override. The
operator S3 settings normally come from the wizard-written persisted file;
`DOSSIER_S3_*` environment variables override it when set
(env > persisted > defaults). See [docs/infra.md](docs/infra.md#configuration).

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
default**: with `DOSSIER_OIDC_ENABLED=false` the gate is a complete pass-through (no
cookies, headers or route changes) and the DD1 LAN-direct posture above is unchanged. Enable
it to harden an instance that will be reached by untrusted clients; it is not a substitute
for network controls.

Auth settings are **environment-only** (never written to `settings.json`) and Compose
forwards them to the `api` service only, so the client secret never reaches worker
containers. Compose interpolates them from the host shell with the defaults below:

| Variable | Default | Meaning |
|---|---|---|
| `DOSSIER_OIDC_ENABLED` | `false` | Enables the OIDC auth gate. Off = unchanged unauthenticated LAN behavior (DD1). |
| `DOSSIER_OIDC_ISSUER_URL` | empty | Provider issuer URL; discovery is fetched at `<issuer>/.well-known/openid-configuration` and its `issuer` must match exactly. Required when enabled. |
| `DOSSIER_OIDC_CLIENT_ID` | empty | OIDC client id. Required when enabled. |
| `DOSSIER_OIDC_CLIENT_SECRET` | empty | Optional confidential-client secret; blank for public PKCE clients. Never logged. |
| `DOSSIER_OIDC_REDIRECT_URI` | empty | Exact callback URL registered with the provider, e.g. `https://dossier.example.test/api/auth/oidc/callback`. Required when enabled. |
| `DOSSIER_OIDC_ALLOWED_GROUPS` | empty | Comma-separated allowed groups, evaluated from the validated id_token's `groups` claim only. Blank permits any authenticated subject. |
| `DOSSIER_COOKIE_SECURE` | `false` | `true` always sets the `Secure` flag on auth cookies; `false` sets it only when the request scheme is `https`. Set `true` behind a TLS-terminating reverse proxy. |

Example local override (generic provider values only):

```bash
DOSSIER_OIDC_ENABLED=true \
DOSSIER_OIDC_ISSUER_URL=https://idp.example.test/realms/dossier \
DOSSIER_OIDC_CLIENT_ID=dossier \
DOSSIER_OIDC_CLIENT_SECRET='<client-secret>' \
DOSSIER_OIDC_REDIRECT_URI=https://dossier.example.test/api/auth/oidc/callback \
DOSSIER_OIDC_ALLOWED_GROUPS=dossier-operators \
DOSSIER_COOKIE_SECURE=true \
docker compose -f compose.yaml -f compose.dev.yaml up -d
```

Enabling requires `DOSSIER_OIDC_ENABLED=true` plus non-blank issuer URL, client id and
redirect URI (the secret is optional). A misconfigured enabled auth **fails closed**:
protected API routes answer 503 `auth_misconfigured` (WebSockets close 1008 before
accept), the session probe answers 200 with `auth_enabled: true, authenticated: false`,
login answers 503, and the startup warning names only the missing setting names.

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

See [docs/architecture.md](docs/architecture.md#dd3---optional-oidc-auth-gate-default-off-2026-12-16) and
[docs/infra.md](docs/infra.md#authentication-optional-oidc) for the design and operator
notes.

## Develop

```bash
uv sync --extra dev
# Host runs ALWAYS boot in setup mode until first-run setup completes: setting
# DOSSIER_S3_* env vars alone does not complete setup (setup_complete reads
# only the persisted marker). Point DOSSIER_CONFIG_DIR at a writable directory
# first - on Windows the default config dir is C:\config, which marker
# writes usually cannot use - then either complete the wizard once (it writes
# <config_dir>/settings.json, the marker, and the key files; the per-boot
# one-time token is in memory only, logged once as setup_token=<token>) or
# write that settings.json yourself with a setup_completed_at marker, as
# tests/conftest.py does for the suite.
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
