# Infrastructure

Compose is the only runtime. Dev and prod are both built images; the API serves the compiled SPA.

## Topology

| Service | Image / Dockerfile | Role |
|---|---|---|
| `migrate` | `docker/api.Dockerfile`, `runtime` | one-shot `alembic upgrade head` + `app.checks --schema-only`, exits 0 |
| `api` | `docker/api.Dockerfile`, `runtime` | FastAPI + SPA + FilmCraft editor on `:80` (published as `${API_PORT:-8000}`) |
| `worker` | `docker/worker.Dockerfile`, `runtime` | CPU jobs: probe, faces, ingest, export, transcribe |
| `worker-gpu` | `docker/worker.Dockerfile`, `gpu` | diarization, ASD, embeddings |
| `filmcraft` | `docker/filmcraft.Dockerfile`, `runtime` | FilmCraft CLI jobs on the `edit` queue |
| `train` | `docker/train.Dockerfile`, `runtime` | profile-gated fine-tuning |
| `postgres` | `pgvector/pgvector:1.0.0-pg19` | source of truth + vector search |
| `valkey` | `valkey/valkey:9-alpine` | queue, progress, locks, cache |

Every image is pinned by digest (`name:tag@sha256:...`); see [Image pinning](#image-pinning).
Each shared-root-context image (`api`, `worker`, `train`, `filmcraft`, `dossier-mcp`) is
built from `docker/<service>.Dockerfile` with a matching
`docker/<service>.Dockerfile.dockerignore` read by BuildKit; the repo-root `.dockerignore`
remains the fallback. The standalone MCP image is built with
`docker build -f docker/dossier-mcp.Dockerfile -t dossier-mcp:dev .`.

Only `api` publishes a port: it is bound to
`${API_BIND_HOST:-0.0.0.0}:8000` (LAN-direct default, DD1 — see
[Published bind](#published-bind-dd1)) and serves the SPA, the API and the
browser editor (`/editor/`) on that one origin — there is no second
editor container or port. Postgres and Valkey stay
on the internal Compose network. `migrate` runs before `api`; both workers also depend on it.
`docker/train.Dockerfile` exposes `dev` and `runtime` stages; `runtime` is the default, so the
profile-gated `train` service builds without a target override.

Named volumes: `pgdata`, `valkeydata`, `uploads`, `workcache`, `config`. Every data root
(resources, datasets, exports, models, runs) lives in the one external S3 bucket; the former
per-root volumes are gone. `uploads` is the API/worker staging area
(`DOSSIER_UPLOAD_DIR=/data/uploads`), separate from masters so large multipart bodies never
land on the image filesystem. The `filmcraft` worker mounts no uploads volume. The browser
editor mounts no volume at all: its assets are embedded in the `api`
image and served from there.
The `workcache` volume (derived/ephemeral - safe to wipe, never backed up) mounts read-write at
`/data` in `api`, `worker`, `worker-gpu`, `filmcraft` and `train`: `worker`, `worker-gpu` and
`filmcraft` use `/data/workcache` as the Tier 2 working-set cache (managed bucket masters
materialize there for subprocess jobs), while the API uses the same volume only as ephemeral
scratch (upload-staging mirrors, thumbnail renders) and streams bucket objects itself, and
`train` uses it only for staging scratch (`/data/runs/.training-scratch`, bounded separately
by `DOSSIER_TRAINING_SCRATCH_MAX_BYTES` — train never pins masters through the Tier 2 cache).
Size the volume for the sum of the Tier 2 per-container cache caps (each cache-using container
enforces `DOSSIER_STORAGE_CACHE_MAX_BYTES` independently; 192 GiB at the 64 GiB default across
`worker` + `worker-gpu` + `filmcraft`), plus headroom for api/train scratch on the same
volume (up to train's scratch bound while a train job runs), or lower the caps per service. The `config` volume holds
the legacy `settings.json`/secret-file archives (one-time import sources, never written)
and, when OIDC auth is used, the `oidc_state.key` state-cookie HMAC key: read-write in
`api` only, read-only in the workers/train. The live runtime settings and encrypted
secrets are in PostgreSQL (`pgdata`). Back the config volume up together with `pgdata`.

`compose.storage.yaml` can bind the mutable volumes (`pgdata`, `valkeydata`, `uploads`,
`workcache`) under `DOSSIER_DATA_HOST` (see `compose.storage.yaml` for its default) when
the system drive is small. See [storage.md](storage.md).

**Upload staging:** the API can ingest synchronously and stage uploads, so `api` mounts
`uploads` **read-write**; re-ingest runs synchronously through the API endpoint.
Staged objects are PUT into the bucket at ingest and the staging tree is scratch, never the
storage of record.

`docker/postgres/init.sql` creates exactly three extensions: `vector`, `pg_trgm`, `citext`. It does
not create a test database. `docker/postgres/test-init.sql` (mounted only by `compose.test.yaml`)
creates `dossier_test`; CI or a fresh test volume is the only place it runs.

## Run

Before the first start, create the Postgres password secret (the `postgres` service reads it on first init, and `api`/`worker`/`worker-gpu`/`train` use it at runtime):

```bash
mkdir -p secrets
printf '%s' 'devpassword' > secrets/postgres_password
chmod 600 secrets/postgres_password
```

The secret file is the single source of the Postgres password; there is no plaintext password environment variable anywhere. It must be unreadable by other users (`chmod 600`). Changing the file later does **not** change an already-initialized database's password: use `ALTER ROLE dossier PASSWORD '...'` (and restart the app services) for that.

Also export `DOSSIER_SETTINGS_KEY` before the first start (at least 32 characters, kept out of
git and backed up with the database):

```bash
export DOSSIER_SETTINGS_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
```

Without it the setup wizard can save no secret: completion fails with coded
`settings_key_missing` and no settings are written.

S3 is the only storage backend, but no host S3 secret files are needed before the first start: the `/setup` wizard stores the endpoint, bucket and encrypted key pair in PostgreSQL. See [Secrets](#secrets).

Then:

```bash
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.override.yaml up --build
```

That is the local-dev overlay (writable dev image targets; also auto-loaded by plain
`docker compose`). Production uses the runtime targets in the base file explicitly:
`docker compose -f compose.yaml up -d --build` (the explicit `-f` excludes the
auto-loaded `compose.override.yaml`).

On first boot (no completion marker in PostgreSQL) the API runs in **setup mode**:
`/health` answers 200, `/readyz` answers 503 with canonical `{status, checks}` plus legacy
`setup_complete: false`, every other API route answers 503 `setup_required`, and the SPA
redirects every route to the standalone `/setup` page. Retrieve the
per-boot one-time token (minted in memory and logged once at boot; it dies with the
process) from the API logs and open the wizard:

```bash
docker compose logs api   # find the setup_token=<token> line from this boot
# open http://localhost:8000 (redirects to /setup) and enter the token
# (restarting the API mints and logs a new token)
```

The wizard collects the S3 endpoint, bucket, region, addressing style and the access/secret
keys, probes the bucket read-only (`HeadBucket`), then downloads, verifies, and uploads the
pinned model artifacts to the bucket's `models/` prefix and only after that succeeds persists
the S3 values plus encrypted secrets and then the completion marker in PostgreSQL, and
invalidates the token; `/setup/*` answers 404 from then on. If the model download/upload fails, setup stays
incomplete with the token valid for a retry from the wizard; already-configured installs
can retry the same download+upload via `POST /api/settings/download-models` (returns
status, 422 when already running or failed). Jobs and newly constructed object stores
pick the persisted config up live — the one exception is worker model materialization at
startup, so if setup completes while a worker is already running, restart that worker so
its models materialize from the bucket (see
[storage.md](storage.md#first-run-setup-wizard-phase-3b)). Requests with a missing or untrusted `Host`
header are rejected fail-closed with 400 `InvalidHost`; the Compose healthcheck probes
`/health` via `127.0.0.1`, so it always sends a trusted loopback `Host` and never flaps
during setup.

- UI: <http://localhost:8000/ui/> (redirects to `/setup` until setup completes)
- Liveness: <http://localhost:8000/health> (always 200)
- Readiness: <http://localhost:8000/readyz> (503 until setup completes and the live S3
  config is configured, then runs the Postgres/Valkey dependency checks)

Stop and keep volumes:

```bash
docker compose -f compose.yaml -f compose.override.yaml down
```

Remove volumes as well (destroys the database and datasets):

```bash
docker compose -f compose.yaml -f compose.override.yaml down -v
```

## Configuration

There is no env file, and the app never reads one. Configuration has two classes
(ADR 0009):

1. **Bootstrap env-only** - needed before the PostgreSQL settings store loads, or
   cryptographic/process material. `compose.yaml`'s `x-app-env` anchor forwards only
   these into `api`, `worker`, `worker-gpu`, `filmcraft` and `train`:
   `DOSSIER_ENV`, `DOSSIER_DATABASE_URL`, `DOSSIER_DATABASE_PASSWORD_FILE`,
   `DOSSIER_VALKEY_URL`, `DOSSIER_CONFIG_DIR`, `DOSSIER_SETTINGS_KEY`, the DB pool knobs
   (`DOSSIER_DB_ECHO`, `DOSSIER_DB_POOL_SIZE`, `DOSSIER_DB_MAX_OVERFLOW`,
   `DOSSIER_DB_POOL_RECYCLE_S`, `DOSSIER_DB_POOL_TIMEOUT_S`) and
   `DOSSIER_EDITOR_TOKEN_SECRET`; `DOSSIER_QUEUE_NAME`/`DOSSIER_WORKER_MAX_JOBS` are set
   per worker service. `DOSSIER_UPLOAD_DIR` and `DOSSIER_ASD_DEVICE` are kept only as
   one-time legacy import sources so the volume-backed staging and GPU ASD defaults survive
   the upgrade; they are ignored afterwards. Compose never forwards `POSTGRES_PASSWORD`
   (there is no such variable; the password is a file secret), `DOSSIER_TEST_DATABASE_URL`
   or
   `DOSSIER_MIGRATION_DATABASE_URL` - the migration URL, when a production override sets
   one, reaches only the `migrate` service (see [Database roles](#database-roles)).
2. **Runtime settings (UI-owned)** - everything else (S3, OIDC, thresholds, backends,
   paths, limits, retention, queue tuning, cookie security, trusted hosts, ...) is stored
   in PostgreSQL and edited in the Settings UI at `/settings` (or through the
   `/api/settings` API). Legacy `DOSSIER_*` environment variables for these keys are
   imported once when the store has no value for the key, then ignored: they are never
   live configuration.

Key bootstrap settings:

- `DOSSIER_ENV` — `dev` or `prod`; `dev` runs the full startup schema check, `prod` does not
- `DOSSIER_DATABASE_URL` — async psycopg URL. Compose passes the password-free
  `postgresql+psycopg://dossier@postgres:5432/dossier`
- `DOSSIER_DATABASE_PASSWORD_FILE` — path to the Postgres password secret;
  `app/config.py` injects it into the DSN at startup
- `DOSSIER_VALKEY_URL` — `redis://valkey:6379/0`
- `DOSSIER_CONFIG_DIR` — legacy state/import location (`/config`): OIDC state-cookie
  key plus the read-only `settings.json`/secret archives
- `DOSSIER_SETTINGS_KEY` — bootstrap `SecretStr` encryption key (>= 32 chars) for
  UI-managed secrets in PostgreSQL. Generate a high-entropy value, e.g.
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Never logged or
  persisted. **Losing it makes every stored secret unreadable** (S3 keys, OIDC
  client secret): keep it with the database backup. Rotating it requires re-entering
  each secret in the UI (or clearing it) after the restart.
- `DOSSIER_QUEUE_NAME` / `DOSSIER_WORKER_MAX_JOBS` — arq queue for this worker
  (`cpu`, `gpu:0`, `edit`, `train`) and its concurrency; Compose sets both per service
- `DOSSIER_DB_ECHO`, `DOSSIER_DB_POOL_SIZE`, `DOSSIER_DB_MAX_OVERFLOW`,
  `DOSSIER_DB_POOL_RECYCLE_S`, `DOSSIER_DB_POOL_TIMEOUT_S` — connection-pool bootstrap
- `DOSSIER_EDITOR_TOKEN_SECRET` — optional editor capability HMAC secret (unset = a
  random process-local secret, so sessions end at restart). The token is a capability,
  not authentication, and is never logged.
- `DOSSIER_API_HOST` / `DOSSIER_API_PORT` / `DOSSIER_UI_DIR` /
  `DOSSIER_FILMCRAFT_UI_DIR` / `DOSSIER_MIGRATION_DATABASE_URL` — bind, baked UI
  paths and migration URL (the images set the UI paths; Compose does not forward them)
- `DOSSIER_RUNS_DIR` is train-only: the training worker reads it directly for its
  scratch root, and Compose sets it on the `train` service only.

Everything else is a runtime setting: edit it in the Settings UI (`/settings`) or the
`/api/settings` API. Each field carries its label, description, type, bounds and
restart-required badge in the UI; the catalog comes from the backend registry
(`app/core/settings_registry.py`). Legacy `DOSSIER_*` env values for runtime fields are
imported once, names-only, and never override stored values.

Most runtime settings apply live (the API/worker refresh the PostgreSQL snapshot per
request/task). Three are persisted immediately but marked restart-required in the UI and
in `PUT /api/settings` responses: `models_dir` (the worker materializes the model cache at
startup), `filmcraft_expected_version` (asserted at edit-worker startup) and
`queue_names` (validated against configured task queues at startup). Restart the
`worker`/`worker-gpu`/`filmcraft` processes that consume them.

### Secrets

The Postgres password is a Compose file secret, not an environment value:

- `secrets/postgres_password` holds it (gitignored; `secrets/.gitkeep` keeps the directory). Keep it mode 600: it must be unreadable by other users.
- `postgres` mounts it and reads `POSTGRES_PASSWORD_FILE` on first init; `api`, `worker`, `worker-gpu` and `train` mount it at `/run/secrets/postgres_password`.
  `app/config.py` reads it through `DOSSIER_DATABASE_PASSWORD_FILE`, so
  `docker compose config` shows only the path. The train image uses a POSIX-sh
  entrypoint that writes a mode-600 pgpass file and exports `PGPASSFILE` because
  training code talks to psycopg directly instead of `app.config`.
- `migrate` receives no env file and none of the app services' environment: it gets the same passwordless `DOSSIER_DATABASE_URL` + `DOSSIER_DATABASE_PASSWORD_FILE` shape (dev reuses the one `postgres_password` secret) and never sees runtime secrets. A production override gives it a dedicated DDL-role secret + `DOSSIER_MIGRATION_DATABASE_URL` instead (see the `migrate` comment in `compose.yaml`).
- The single shared object-store key pair is stored **encrypted in PostgreSQL**
  (`settings_secrets`, Fernet ciphertext under `DOSSIER_SETTINGS_KEY`): entered in the
  first-run `/setup` wizard or rotated in the Settings UI, write-only over the API. There
  is no per-service key in v1, so every backend service can read, write and delete the
  whole bucket (accepted risk, see [storage.md](storage.md)). `postgres` and `migrate`
  never see the plaintext. The old `/config/secrets/s3_*` files are import-only archives.
  The values are never environment variables and never logged.
- `DOSSIER_SETTINGS_KEY` is bootstrap material like the Postgres password: it must be
  backed up (with `pgdata`) but never committed. Losing it leaves the encrypted secrets
  unreadable (coded errors, no plaintext fallback); rotating it means re-entering the S3
  keys and OIDC client secret in the UI.

The secret path is overridable with `POSTGRES_PASSWORD_FILE=/path/to/file`.
When OIDC auth is used, the state-cookie HMAC key lives on the same config volume at
`/config/oidc_state.key` (created on first need, mode 0600, atomic); include it in the
config-volume backup. See [Authentication (optional OIDC)](#authentication-optional-oidc).

### Authentication (optional OIDC)

Dossier includes an optional OIDC authorization-code + PKCE gate, **off by default**. With
OIDC disabled the middleware is a complete pass-through (no cookies, headers
or route changes) and the DD1 LAN-direct posture is untouched. Enable it to harden an
instance reached by untrusted clients; keep network controls and TLS as well.

Configuration is UI-owned: Settings > Authentication (or `/api/settings`), persisted in
PostgreSQL with the client secret encrypted under `DOSSIER_SETTINGS_KEY`. Required when
enabled are a non-blank issuer URL, client id and redirect URI; the client secret is
optional (public PKCE clients). The settings API rejects enabling OIDC without the three
required values, and rejects clearing one while it stays enabled. The user-facing
settings table and token workflow are in [authentication.md](authentication.md).

- **Provider requirements.** Register the exact redirect URI configured in
  Settings (for example
  `https://dossier.example.test/api/auth/oidc/callback`) as an authorization-code client
  with PKCE S256. Discovery is fetched from
  `<issuer>/.well-known/openid-configuration`; its `issuer` must match the configured
  issuer and it must advertise the authorization, token and JWKS endpoints.
  id_tokens must be signed with RS256, RS384 or RS512 and pass iss/aud/azp/exp/nbf/iat/sub/
  nonce validation against the issuer JWKS. No TLS verification is disabled. If the
  provider advertises a userinfo endpoint it is fetched fail-closed (display profile only;
  it never overrides id_token claims or supplies groups).
- **Allowed groups.** The comma-separated allowed-groups setting is checked
  against the validated id_token's `groups` claim before userinfo is fetched. A blank list
  admits any authenticated subject; a missing or malformed `groups` claim is denied when a
  list is configured (callback 403 `oidc_group_denied`).
- **Sessions, CSRF and cookies.** Successful login persists `auth_users` and
  `auth_sessions` (migration `0024`; raw session tokens are never stored, only their
  sha256 hash) and sets the `dossier_session` cookie: HttpOnly, SameSite=Lax, Path=/,
  max-age 7 days, `Secure` per the Secure-cookies setting/request scheme. Sessions expire
  after 12 h idle or 7 d absolute, with a 60 s touch throttle. Protected API mutations
  require `X-CSRF-Token` matching the session-bound token (403 `csrf_invalid`); GETs are
  exempt. The login flow uses a signed 5-minute `dossier_oidc_state` cookie and validates
  `next` as a local path only.
- **API tokens and the public API.** When OIDC is enabled, signed-in users mint
  `dos_` tokens (Settings > API access tokens, or `POST/GET /api/auth/tokens` and
  `DELETE /api/auth/tokens/{token_id}` with the session CSRF header) for
  `Authorization: Bearer` calls. Only the SHA-256 digest is stored (`auth_tokens`,
  migration `0026`); expiry is required (90 d default, 365 d maximum), scopes are
  `read`/`write` (write implies read), revocation is immediate and `last_used_at`
  updates at most once a minute. Tokens are refused on settings, setup, token
  management, OIDC/login/logout and editor capability paths, and never
  authenticate `/ws/jobs`. With OIDC disabled a bearer header is ignored and the
  token routes answer 404. The committed public contract is
  `contracts/openapi-v1.json`: an allowlisted, JSON-only `/api/v1`
  surface with `bearerAuth`/`cookieAuth`; existing `/api` UI routes are
  unchanged. Token hashes are part of `pgdata` backups; the plaintext exists
  only in the client that received it, so revoke and re-mint after a leak.
- **Reverse proxy / TLS guidance.** When TLS terminates at a reverse proxy and the API
  itself sees plain HTTP, enable the Secure-cookies toggle so auth cookies always carry
  `Secure` regardless of the scheme the API observes; serve the app over HTTPS only in
  that case. With it disabled (default) cookies are marked `Secure` only
  when the request scheme seen by the API is https. Add the public hostname to
  Trusted hosts as usual for non-loopback hosts.
- **State key and backup.** The state-cookie HMAC key is created on first login/callback
  need at `<config_dir>/oidc_state.key` (32 random bytes, atomic `O_EXCL` create, mode
  0600; parent config dir must exist). In Compose that is `/config/oidc_state.key` on the
  `config` volume, read-write in `api` only. Include it in the config-volume backup;
  losing it only invalidates in-flight 5-minute state cookies, not database sessions.
  Back up `DOSSIER_SETTINGS_KEY` with `pgdata` (the OIDC client secret is encrypted with
  it).
- **Setup wizard.** `AuthGateMiddleware` sits after `SetupGateMiddleware` and
  `/api/setup/*` is public, so the first-run wizard works without a login; protected API
  and WebSocket routes are gated once setup completes.
- **Misconfiguration fails closed.** If the stored config has OIDC enabled but issuer
  URL, client id or redirect URI is blank (the settings API refuses to create it; a
  legacy import or direct database write can), protected API routes answer 503
  `auth_misconfigured` and WebSockets close 1008 before accept; the session probe
  `GET /api/auth/session` answers 200 `{auth_enabled: true, authenticated: false}`, login
  answers 503, and the startup warning lists the missing setting names only (never
  values). **Recovery:** the gate also blocks `/api/settings`, so repair the rows in
  PostgreSQL directly (`settings_values`: set `oidc_enabled` to `false` or fill the
  missing values, then bump `settings_state.revision`). The per-request snapshot refresh
  applies it without a restart. Other
  error codes: protected API 401 `auth_required`, 403 `csrf_invalid`; session lookup
  failure 503 `auth_unavailable`; login discovery failure 502 `oidc_discovery_failed`;
  callback 400 `oidc_invalid_state`, 401 `oidc_invalid_token`, 403 `oidc_group_denied`,
  502 `oidc_unavailable`, 503 `auth_unavailable`; disabled auth routes 404
  `oidc_not_configured`. Session lookup errors fail closed too.
- **Users and limits.** Users are auto-provisioned by immutable `(issuer, subject)` with
  `email`/`name`/`preferred_username` refreshed per login. Every admitted user has full
  application access; per-user roles/authorization are not implemented in this phase.
  There are no local passwords. `POST /api/auth/logout` deletes only the local session and
  clears the cookie (204); the provider session is untouched.
- **UI behavior.** When auth is enabled and the session is unauthenticated the SPA shows a
  sign-in screen with a single "Continue with single sign-on" link to
  `/api/auth/oidc/login?next=...`; when authenticated the shell shows the user identity
  and Logout. With auth disabled the UI is unchanged.

### Image pinning

Every image is pinned as `name:tag@sha256:<multi-arch index digest>`.
`.github/dependabot.yml` refreshes the docker and docker-compose pins weekly.
To update manually, resolve the new digest and replace it while keeping the
tag:

```bash
docker buildx imagetools inspect python:3.14-slim --format '{{.Manifest.Digest}}'
```

Review upstream release notes before merging; `docker compose config` checks
syntax, not that a digest still exists.

## Test database

Tests need a disposable `dossier_test` database; never point them at `dossier`.
`tests/conftest.py` validates `DOSSIER_TEST_DATABASE_URL` through the
exact-pinned `quoin_devtools.pytest_helpers.require_destructive_database_url`
guard: it normalizes PostgreSQL URLs (rejecting malformed/non-PostgreSQL
schemes) and fails closed for database names that do not contain `_test`
(without echoing credentials) before any migration runs.
`DOSSIER_TEST_ALLOW_DESTRUCTIVE=1` explicitly acknowledges destruction of a
disposable database with another name. When the variable is unset, the
documented container default (`.../dossier_test`) still applies; an explicitly
empty value fails closed.

Host (disposable project; publishes Postgres on
`127.0.0.1:${POSTGRES_TEST_PORT:-55432}` — set `POSTGRES_TEST_PORT=55433` to
avoid clashing with a live-project database already on the default 55432;
always pass `-p dossier-test`, since `compose.yaml` pins `name: dossier`):

```bash
$env:POSTGRES_TEST_PORT='55433'
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml up -d postgres
$env:DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
uv run pytest -q
```

Container (the default `postgres:5432`, matching `docker compose exec api`):

```bash
docker compose -f compose.yaml -f compose.override.yaml exec \
  -e DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test \
  api uv run pytest
```

App containers do not receive `DOSSIER_TEST_DATABASE_URL`, and
`tests/conftest.py`'s default only matches the default dev password
(`devpassword`). With a different secret, pass the URL explicitly (derive the
password from the secret; URL-encode it if it contains reserved characters):

```bash
docker compose -f compose.yaml -f compose.override.yaml exec \
  -e "DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://dossier:$(cat secrets/postgres_password)@postgres:5432/dossier_test" \
  api uv run pytest
```

`test-init.sql` is a Docker entrypoint script: it runs **only when the `pgdata` volume is created**.
On an existing volume create the database once yourself:

```bash
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml exec postgres createdb -U dossier dossier_test
```

`tests/conftest.py` runs `alembic upgrade head` against the test database, so revision `0001`
creates the extensions inside it.

## Database roles

The preferred production shape has two roles:

- a DDL-capable migration role used only by `migrate` via `DOSSIER_MIGRATION_DATABASE_URL`;
- a runtime role with no `CREATE`/`ALTER` rights used by `api` and workers.

The development bootstrap creates one `dossier` superuser, so both URLs point at it in dev. Before
exposing or upgrading a non-empty production database, create the separate roles and move the
migration URL out of the API environment.

Migrations never run in the API process. The API can start while Postgres is briefly unavailable;
`/readyz` (503 with canonical `{status, checks}` plus legacy `setup_complete: false`
pre-setup, 503 with canonical `{status, checks}` plus legacy `s3_configured: false` and
`reason: "s3_not_configured"` post-setup while the live S3 config is incomplete, then the
Postgres/Valkey dependency checks) returns
503 with `database`/`valkey` state instead of crashing, while `/health` stays a pure liveness
check that never touches a dependency — the two must stay separate or workers, which wait on
`service_healthy`, wedge behind a setup-mode API.

## Hardening and limits

The `api`, `worker`, `worker-gpu`, `filmcraft` and `train` runtime images run as `dossier` (uid 10001). `/data/*` mount
points exist in the image, so a fresh named volume inherits that ownership. Volumes created
earlier (root-owned) need a one-time fix before switching. `docker compose ... config --images`
lists the real image names (e.g. `dossier-api`, `dossier-worker`; all app images run as 10001).
One line per volume, copy-pasteable in bash or PowerShell:

```bash
docker run --rm --user root -v dossier_uploads:/data/uploads --entrypoint chown dossier-api -R 10001:10001 /data/uploads
docker run --rm --user root -v dossier_workcache:/data --entrypoint chown dossier-api -R 10001:10001 /data
docker run --rm --user root -v dossier_config:/config --entrypoint chown dossier-api -R 10001:10001 /config
```

Verify the image-side ownership manually at release time (no automated test builds the worker
image; this replaces the former Dockerfile text check):

```bash
docker build -f docker/worker.Dockerfile --target runtime -t dossier-worker:check .
docker run --rm --entrypoint stat dossier-worker:check -c '%U:%G %n' /data/resources
# expect: dossier:dossier (uid/gid 10001), so a fresh `resources` volume
# inherits dossier ownership on first mount.
```

(The former per-root data volumes — `datasets`, `models`, `runs`, `exports`, `resources` — are
retired with the S3-only cutover; see the runbook in [storage.md](storage.md).)

The dev targets are writable (`compose.override.yaml` sets `read_only: false`) and run as the same `dossier`
user: they install and run through `uv` with `HOME` and caches under `/tmp`, and tests write into
`/app`. Volumes created by the earlier root-running dev targets stay root-owned, so an upgraded dev
environment must either `docker compose -f compose.yaml -f compose.override.yaml down -v` or run the chown
lines above once. The runtime services use
`init: true`, `cap_drop: [ALL]`, `no-new-privileges`, and — since DT10 —
every app service (`api`, `worker`, `worker-gpu`, `filmcraft`, `train`
and the one-shot `migrate`) has a read-only root filesystem with a
size-bounded, `noexec,nosuid,nodev` `/tmp` tmpfs. `postgres` keeps its
default capabilities because its entrypoint chowns the data directory
and then drops privileges to the `postgres` user (gosu/setpriv needs
CHOWN/SETUID/SETGID); its writes stay on the `pgdata` volume. `valkey`
also keeps a writable rootfs and default capabilities (appendonly
writes land on its `valkeydata` volume). No other service publishes a
port or needs capabilities: the GPU reaches `worker-gpu`/`train`
through the device reservation, not a capability.

Per-service dispositions (DT10; pinned by `tests/test_ci_integrity.py`):

| Service | Rootfs | `/tmp` tmpfs | What writes `/tmp` (evidence) |
|---|---|---|---|
| `postgres` | writable (waiver: entrypoint chown + privilege drop) | — | nothing; data on `pgdata` |
| `valkey` | writable | — | nothing; appendonly data on `valkeydata` |
| `migrate` | read-only | `256m` | uv cache only (alembic writes nothing else) |
| `api` | read-only | `1g` | uv cache; one pinned model download at a time (largest pinned artifact ≈211 MiB) and the streamed downstream consumer model temp; thumbnail/manifest temps. Upload staging is on the `uploads` volume in Compose, not `/tmp` |
| `worker` | read-only | `3g` | Sized from the transcribe worst case (DT10 fix round 1): one scratch WAV per job and no chunk copies — `extract_wav` writes the single destination directly (`app/media/audio.py:588`) and the ASR backends read it without temp files (`app/asr/` has no tempfile use; transcript/SRT render in memory to bytes). Rate 16,000 Hz × 2 B mono = 32,000 B/s (`DEFAULT_SAMPLE_RATE` `app/media/audio.py:27`, s16 resampler `app/media/audio.py:236`) × duration bound = transcribe job timeout 6h (`app/queue/tasks.py:584`) = 691,200,000 B/job × 4 concurrent slots (`worker_max_jobs` default 4, `app/config.py:572` / `compose.yaml:137`; the cpu worker does not override it) = 2,764,800,000 B, plus the largest single model-download temp (220,623,486 B, startup materialization) and uv-cache/thumb headroom → 3 GiB covers the 2,985,423,486 B derived worst case |
| `worker-gpu` | read-only | `1g` | same runtime shape as `worker`; Compose pins `DOSSIER_WORKER_MAX_JOBS=1` |
| `filmcraft` | read-only | `1g` | `HOME`/XDG dirs, fontconfig cache, `FILMCRAFT_DATA_DIR`, uv cache (all under `/tmp` in the image env). Render/export staging is on the `workcache` volume, never `/tmp` |
| `train` | read-only | `256m` | entrypoint pgpass file (`mktemp` under `/tmp`), training-storage temp staging of single small objects, torchrun temp files. Datasets, runs, models and checkpoints live on the `/data` volumes |

All tmpfs mounts carry `noexec,nosuid,nodev`: `/tmp` holds data and
caches only, never executed code (binaries run from the image layer).

### Published bind (DD1)

The one published port is the API's, and its default bind is
LAN-direct: `${API_BIND_HOST:-0.0.0.0}:8000` in both `compose.yaml` and
`compose.override.yaml` (DT10 flipped the previous loopback default; the
in-container uvicorn listens on `--host 0.0.0.0 --port 80`, the host
port is `${API_PORT:-8000}`, and the Compose healthcheck probes
`127.0.0.1:80` inside the container).

**Trusted-LAN warning.** Any device that can reach the host on the LAN
can reach the app. Per-user authentication is the optional OIDC gate
and is **disabled by default** (see
[Authentication (optional OIDC)](#authentication-optional-oidc) and
DD3 in architecture.md); with it off the gates that remain are the
setup-token wizard before first configuration, the trusted-`Host`
allowlist, and per-session editor capability tokens. Treat the LAN
(or VPN) as the trust boundary and do not port-forward this bind; enable
OIDC before exposing the API beyond a trusted LAN.

Loopback hardening profile — publish on the host's loopback only:

```bash
API_BIND_HOST=127.0.0.1 docker compose up -d   # PowerShell: $env:API_BIND_HOST='127.0.0.1'
```

Two factual implications of the app code, unchanged by the flip:

- First-run setup stays loopback-only: the wizard requires a loopback
  `Host` plus the per-boot one-time token logged host-side
  (`setup_token=`), so setup is completed from the host itself
  (`http://localhost:8000` still works under the `0.0.0.0` bind, which
  includes loopback) or an SSH tunnel — a LAN browser cannot complete
  setup even though it can reach the port.
- LAN access by hostname/IP additionally needs that name in the
  trusted-host allowlist (Settings > Authentication, `trusted_hosts`,
  comma-separated; persisted in PostgreSQL. Legacy
  `DOSSIER_TRUSTED_HOSTS` is an import source only); loopback names
  (`localhost`, `127.0.0.1`, `::1`) are always trusted, anything else
  gets `400 InvalidHost`.

Nothing else was widened: `postgres`, `valkey`, the workers and
`migrate` publish no ports in the base/dev files, and
`compose.test.yaml` still publishes Postgres on
`127.0.0.1:${POSTGRES_TEST_PORT:-55432}` for host-side tests only.
`compose.storage.yaml` changes volumes only, no binds.

Documented limits (CPU services only):

| Service | `mem_limit` | `cpus` |
|---|---|---|
| `api` | 2g | 2 |
| `worker` | 6g | 4 |
| `filmcraft` | 8g | 4 |
| `postgres` | 2g | 2 |
| `valkey` | 512m | 1 |

`worker-gpu` and `train` are deliberately unlimited: starving inference or training is worse
than a noisy neighbour. `stop_grace_period` is `1m` for `worker` and `filmcraft` and `5m` for
`worker-gpu`/`train`. arq waits for the running job, so a job longer than the grace period is
killed by Docker and its row stays `running` until `reconcile_jobs` repairs it. Logs rotate at
10 MB with 3 files per service (`json-file`).

## Worker queues

Each worker imports `app.queue.settings.WorkerSettings`. arq 0.28 has no `--queue` flag, so the
queue comes from `DOSSIER_QUEUE_NAME` in the service environment (`cpu` for `worker`, `gpu:0` for
`worker-gpu`, `edit` for `filmcraft`). `functions` is derived from `TASK_REGISTRY`:
probe/ingest/face detection, exports and local `transcribe` on CPU; diarization, voice/face
embedding, ASD and the `analyze_episode` pipeline on `gpu:0`; eval and fine-tuning on the
profile-gated `train` queue.
Creating an episode enqueues `analyze_episode` automatically; the individual kinds remain
available for targeted re-runs. Enqueue paths must use arq 0.28's `_queue_name` keyword, not the
older `_queue` (which would be treated as a task argument).

The worker image installs the `asr` extra (`faster-whisper`) in both its dev and runtime
targets; the API and FilmCraft images do not, so `app/asr` imports the library lazily and the
API can still import the task registry. `transcribe` publishes the transcript/SRT generations
under the episode's bucket workspace (`analysis/transcript/gen-<n>.json`,
`analysis/captions/gen-<n>.srt`, pointer-flipped in the DB) for an episode (mono 16 kHz WAV extracted from the same program/audio
source the rough cut uses), and `filmcraft_build` then imports a copy of the SRT
remapped onto the rough cut's gap-compressed output timeline (the stored file
stays in absolute program time). It runs once
(`max_tries=1`, 6 h timeout): a failed run is re-driven by the operator, and a second run either
republishes identical output or fails with a conflict when another run published meanwhile.

The API enqueues through `POST /api/jobs` with `{kind, episode_id?, params}`, returns 202, and is
idempotent per `(episode_id, kind, params)`; the index treats NULL episodes as equal. The rerun set
(`RERUN_SUCCEEDED_KINDS`) resets a succeeded row instead of returning it: the maintenance sweeps
(their input is the whole store) and every per-episode analysis step - `analyze_episode`,
`detect_faces`, `embed_faces`, `diarize_episode`, `embed_voices`, `transcribe`, `detect_asd` and
`backfill_asd_tracks` - because a source rebuild, a re-diarize or a newly synthesized program mix
changes what "done" means. The snapshot exports reset through their own routes. FilmCraft render
and export, and the training kinds, stay idempotent: each is keyed on an immutable revision or
dataset, so its result cannot go stale. Only registered
kinds are accepted (unknown kind -> 422); `POST /api/jobs/{id}/cancel` marks the row cancelled and
best-effort aborts the arq job.
`GET /api/jobs` filters by `status`, `kind` and `episode_id`; `/ws/jobs` polls the newest 50 jobs
once per second.

GPU handlers take `lock:gpu:<device>` (`SET ... NX PX 300000`, a 5-minute lease) with a
heartbeat at one third of it (100 s) that extends via Lua compare-and-pexpire; release is a Lua
compare-and-delete in `finally`. A second job on the same device fails fast. `worker-gpu` runs
with `DOSSIER_WORKER_MAX_JOBS=1`, and the `train` profile also reserves `gpu:0`, so never run
`train` and `worker-gpu` together. A failed/cancelled row can be re-enqueued under the same id
after the input is unchanged; enqueue clears that id from arq's abort set first, because a cancel
leaves the marker behind and the worker would otherwise abort the *next* run of the same id before
it starts. `reconcile_jobs` (cpu queue) repairs rows whose arq job vanished.
`gc_resources` and `gc_exports` (also cpu) are maintenance sweeps: a repeated request re-runs them
instead of returning the succeeded row, and both report counts only. See
[storage.md](storage.md#garbage-collection).

The editor session lists the episode's masters: one virtual name per *physical*
master (the mic rows of a multi-track angle share its file, so the same 11 GB
MOV is never listed twice), each streamed by the API through the shared ranged
response. There is no proxy encode, no gate and no waiting state: opening the
editor never queues a job. A session payload states each master's exact size so
the SPA can tell the operator what the open will download. The editor header
also offers **Render stills** and **Export video**, which enqueue
`filmcraft_render` / `filmcraft_export` for the head revision (track them in
Jobs; exports download from the revision's export route) and render from those
same masters, plus **Download for desktop editing**, which states the bundle's
size and downloads it for the official desktop app (below).

Worker consolidation (one merged worker for the `cpu` and `gpu:0` queues) is
not pursued: arq serves one queue per worker with FIFO order and no priority,
so a merged worker risks head-of-line blocking behind long GPU-lane jobs and
coupled `max_jobs`/heartbeat behaviour. The measured experiment produced no
valid merged-arm evidence (its first repetitions were voided by a harness
timing bug, since fixed), so the CPU/GPU split stays. `DOSSIER_ROUTE_BY_DEVICE`
remains an experiment-only routing flag, default off.

Workers run the registry/schema checks on startup in dev, freeze the registries and dispose the
engine on shutdown. On a Windows host, psycopg's async driver rejects the default Proactor event
loop, so a manual worker run must use a Selector loop (Compose workers run Linux and are
unaffected):

```powershell
$env:DOSSIER_QUEUE_NAME='cpu'
uv run python -c "import asyncio; asyncio.set_event_loop(asyncio.SelectorEventLoop()); from arq.worker import run_worker; from app.queue.settings import WorkerSettings; run_worker(WorkerSettings, burst=True)"
```

### FilmCraft (`edit` queue)

`filmcraft` builds `docker/filmcraft.Dockerfile`: the pinned `python:3.14-slim` base, ffmpeg,
fontconfig, `fonts-noto-core` (OFL, includes Hebrew) and the official FilmCraft 0.21.1 Linux
release. The archive is downloaded at build time and verified against its published sha256; the
binary is never committed. The image runs as uid 10001 with a read-only root filesystem and one
job at a time (`DOSSIER_WORKER_MAX_JOBS=1`); `HOME`, the `XDG_*` caches, the fontconfig search
path and `FILMCRAFT_DATA_DIR` (the image env) all live on the `/tmp` tmpfs.

On startup the `edit` worker asserts `filmcraft-cli --version` equals
`DOSSIER_FILMCRAFT_EXPECTED_VERSION` (`0.21.1`); every other queue skips the check and never
spawns the CLI. `app/edit/runner.py` invokes the CLI as an argv list (never a shell), drains
stdout/stderr in reader threads, and on timeout or cancellation terminates the whole process
group (`SIGTERM` then `SIGKILL`; `terminate` then `taskkill /T /F` on Windows) before surfacing
`FilmCraftTimeout` or re-raising the cancellation.

Media tasks on the `edit` queue all run against one immutable stored revision and publish
atomically:

- `filmcraft_render` renders validated PNG stills under
  `analysis/edit/qc/<revision>/<name>/` (cut boundaries plus evenly spaced frames by default).
- `filmcraft_export` renders to local scratch, probes the file (one H.264 video stream, AAC
  when the sequence has audio, duration within one frame), then publishes to the bucket:
  generation media first and the `<name>.json` sidecar marker last. An existing name is never
  overwritten (409, via the conditional marker PUT); the ranged download endpoint resolves
  through that marker.

Both are `max_tries=1` with timeouts of 10 min (render) and 4 h (export);
`job.params` keeps `revision`/`name` so a retry re-runs the exact revision. A
failure or cancellation kills the CLI/ffmpeg tree and leaves no partial output.
Both pin the revision's media from the bucket masters into the working-set cache.

The browser editor opens `POST /api/episodes/{id}/edit/session` and receives a short-lived
capability token plus virtual names for the project, the episode's masters and the active show
resources. Sessions are process-local (no table): a restart or a newer session invalidates the
old token. There is no encode to wait for: the media names are the masters themselves, and the
route never queues a job. Media and resource bytes are served with `Range`/HEAD support under
the same session allowlist and `Cache-Control: no-store`; the token travels in
`X-Dossier-Edit-Token` (or the `token` query parameter, which the `uvicorn.access` log filter
redacts) and is never logged.

### FilmCraft editor, served by the API

There is no separate editor container or port. `docker/api.Dockerfile`
downloads the pinned FilmCraft 0.21.1 web release at build time, verifies
it, precompresses the wasm/js/html, and copies it into the API image at
`app/filmcraft-ui` (`DOSSIER_FILMCRAFT_UI_DIR`). The API serves it on the
main origin at `/editor/` (and `/editor/{path:path}`) with GET/HEAD; the
handler 404s when the assets are absent (dev/test trees) and never serves
anything outside that root. The web release is the pinned asset

- `https://github.com/storytold/filmcraft/releases/download/v0.21.1/filmcraft-web-0.21.1.zip`
- sha256 `76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854`

downloaded by BuildKit at build time with `ADD --checksum=sha256:<digest>` and never committed;
the Dockerfile also asserts the 69,985,540-byte wasm. It is a single-threaded build, so the API
deliberately sends **no** COOP/COEP headers for `/editor/`. Assets are precompressed at build
time and the matching `.gz` sidecar is served when the client sends
`Accept-Encoding: gzip` (with `Vary: Accept-Encoding`); hashed js/wasm URLs
are `public, max-age=31536000, immutable`, everything else under `/editor/`
is `no-cache`. The wasm is served explicitly as `application/wasm`. The
editor is frameable only by the same origin: `/editor/` responses carry
`Content-Security-Policy: frame-ancestors 'self'` and no
`X-Frame-Options`, while every other path keeps `X-Frame-Options: DENY`
(and the SPA keeps `frame-ancestors 'none'`). `X-Content-Type-Options:
nosniff` and `Referrer-Policy: no-referrer` apply everywhere.

There is no proxy any more: the editor, the SPA and the API are one
origin, so the iframe's session, media (`^/api/episodes/[^/]+/edit/`) and
show-resource (`^/api/shows/[^/]+/resources/`) calls go to the API
directly. The media and project URLs the host fetches carry the session
token in the query string, so the API's access-log redaction (not a proxy
access log) keeps tokens out of the logs, and every message shown in the
SPA is token-scrubbed first. Range requests and project uploads are
handled by the API session routes themselves.

`/host/` is only a redirect, kept as bookmark compatibility for the old
host page: `/host/?episode=<uuid>` (or `/host?episode=<uuid>`) answers
307 to `/ui/episodes/<uuid>/editor`, and anything else — a missing or
invalid episode id, or a static host file path — is a 404. The host page
itself is gone; its bridge logic now lives in the SPA at
`web/src/features/editor/` (`useEditorSession` + `hostLogic` +
`streamImport`).

The in-app editor page requires a valid episode id, creates the session,
waits for the same-origin `filmcraft:ready` message, streams every media
and resource under its virtual name into the editor, streams the project
from `/api/episodes/{id}/edit/project?browser=1` (the token rides only the
host's fetch URL) and opens it from the resulting file, and writes each
`filmcraft:save` project payload back with `PUT`, `If-Match: "rev-<base>"` and
`X-Dossier-Edit-Token`. A stale base is a 409 and writes nothing; after a successful save the
session is stale by design, so the page says so and offers Reopen (a reload that starts a fresh
session and a fresh editor) instead of reusing the old token. The header's **Download for desktop
editing** button states the bundle size first (the session route reports it) and
starts the archive download with the capability in that request's query string,
exactly like the host's media fetches. Non-project saves (exports,
captions, interchange) are browser downloads, not revisions. The token lives in page memory
only: it is never in the page's address, history or storage. The only request URLs that carry it
are the host's own media and project fetches and the bundle download, all of which the access-log
redaction covers.

**Editor media rule: masters only.** A session's media names are the episode's
physical masters, served by the API exactly as stored (HEVC 4K included); the
pinned FilmCraft bundle decodes them through WebCodecs when available and
falls back to its own HEVC decoder. There is no transcode, no browser proxy and
no `filmcraft_proxy` job anywhere in the product: nothing to prepare, nothing
to wait for, and the page shows an upfront notice naming the total master size
(each media item carries `size_bytes`) because every file downloads in full on
open. The 2026-12-12 "Known defect" note that claimed the pinned release
implements no bridge was wrong: the 0.21.1 release served here installs
`window.filmcraft` with `importFiles`/`openProject` and posts
`filmcraft:ready/save/dirty/failed` (verified live 2026-12-13, including an
11,029,612,157-byte HEVC master imported at its exact size and played).

**Desktop editing bundle.** `GET /api/episodes/{id}/edit/bundle` states the size
of a one-click bundle (the head `.fcproj` plus every master and show resource it
opens) and `/api/episodes/{id}/edit/bundle/download` streams it as a zip for the
official FilmCraft desktop app. The archive is built on the fly from the stored
objects: nothing is staged on disk or held in memory, entries are stored rather
than re-compressed, and an entry that can reach the format's 4 GiB limit is
declared zip64 up front (an unseekable stream cannot patch its local header
afterwards). The project sits at the archive root and each file under
`files/<name>` with its session virtual name; the project embeds those names
**relative** (`files/<name>`), because a desktop build opens a stored relative
path from the project file's own folder, while a leading slash would name an
absolute host path. The bundle carries the episode's physical masters plus the
active show resources, and leaves out a master the project never opens, so a
~30 GiB episode does not ship an unused 11 GB angle. The route uses the same
session capability as the media routes (header, or the `token` query the access
log redacts; never a file name), a `HEAD` answers the size headers without
building the archive, and the download is named
`<episode-slug>-r<revision>-desktop.zip`. **Round trip:** edit the extracted
project in the desktop app, then upload only the saved `.fcproj` with
`PUT /api/episodes/{id}/edit/project?browser=1`, `If-Match: "rev-<the revision
the bundle came from>"` and a fresh `X-Dossier-Edit-Token`; the save route
accepts the bundle's relative `files/<name>` spelling, restores the canonical
host paths and lands a new revision, and render/export stay server-side on the
masters. Editor sessions are process-local and expire (12 h by default), so a
re-upload after an API restart or past the TTL is **401** with the message to
reopen the episode - reopen it (which mints a new session), download the bundle
again if the head moved, and retry. Upload the edited project through the
`browser=1` route only: the raw route stores bytes verbatim, so a
bundle-relative project sent there would not resolve its media. **Windows
desktop is the tested target; macOS is untested.**

The host does not use upstream `importUrl` for media or the project. That
helper assembles the whole HTTP response via `resp.blob()` before
registering the file, while a progressive `response.body` reader receives the
same bytes with bounded JS heap. Instead the host
streams each session file itself (`streamImport.ts`): it fetches the
token-appended URL, reads the body progressively, coalesces chunks into
8 MiB Blob parts (releasing each chunk buffer as its part wraps, so JS
heap stays bounded whatever the file size), builds a `File` in the iframe
realm (`new iframe.contentWindow.File(parts, name)`, with the parent-realm
`File` as fallback), and calls `filmcraft.importFiles([file])`. The
project is streamed the same way, named by the last path segment of its
URL, and passed as a `File` to `openProject`, so the session token never
reaches the editor. A `Content-Length` mismatch fails the import instead
of registering a truncated file, and reopening or leaving mid-transfer
aborts the fetch. Upstream's `keep_media` additionally copies imported
media into OPFS (≤ 4 GiB), so editor sessions consume browser-profile
disk on top of page memory. **Free disk in the browser profile is the real
constraint**: the earlier multi-hundred-MB `Failed to fetch` failures came
from a nearly-full profile disk, not from a blob-size ceiling, so check
free space before opening a large episode.

The Dossier SPA links to the editor from an episode (show page row and
episode page) with “Open in editor”, which navigates in-app to
`episodes/:id/editor` in the same tab. No extra setting, container or
port is needed.

## GPU (Windows / Docker Desktop)

- Host: Windows NVIDIA driver + Docker Desktop with the WSL 2 backend.
- Verify once:

  ```bash
  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
  ```

- Compose reserves `gpu:0` with `deploy.resources.reservations.devices` (`driver: nvidia`,
  `device_ids: ["0"]`, `capabilities: [gpu]`); `NVIDIA_VISIBLE_DEVICES` is not set by hand.
- One job per GPU: `worker-gpu` sets `DOSSIER_WORKER_MAX_JOBS=1` and each GPU handler also
  acquires `lock:gpu:0` in Valkey, heartbeats it, and releases it in `finally`. Do not run the
  `train` profile at the same time as `worker-gpu`; both reserve `gpu:0`.
- Masters live in the bucket and materialize onto the `workcache` volume (Docker's own disk),
  not a secondary-drive bind mount (non-system drives go through virtiofs and are slow for
  multi-GB masters). If host access is required, use a WSL 2 path or a NAS share.
- Pin the `pytorch/pytorch` tag in `docker/train.Dockerfile` to the host driver's CUDA version.

## Backup and restore

Take a logical dump before applying a migration to a non-empty database:

```bash
docker compose -f compose.yaml -f compose.override.yaml exec -T postgres \
  pg_dump -U dossier -d dossier -Fc > dossier-$(date +%Y%m%d-%H%M).dump
```

Restore into an empty database:

```bash
docker compose -f compose.yaml -f compose.override.yaml stop api worker worker-gpu
docker compose -f compose.yaml -f compose.override.yaml exec -T postgres \
  pg_restore -U dossier -d dossier --clean --if-exists < dossier-YYYYMMDD-HHMM.dump
docker compose -f compose.yaml -f compose.override.yaml up -d
```

Back up `pgdata`, the `config` volume, the bucket and **`DOSSIER_SETTINGS_KEY`** together,
consistently: the bucket holds every data root (masters, models, runs, exports, resources),
PostgreSQL holds the runtime settings, encrypted secrets and the setup marker, and the
config volume holds only the OIDC state-cookie key (plus legacy archives). Losing the
settings key makes the encrypted secrets unreadable (re-enter the S3 keys and OIDC client
secret in the UI); losing `oidc_state.key` only invalidates in-flight 5-minute login state
cookies. The `workcache` volume is derived/ephemeral scratch and is never backed up.

The procedure is exercised automatically by `tools/backup_restore/run_drill.py`
in the CI `backup-restore` job (local invocation in the Verification section of
`AGENTS.md`). Against disposable real services it migrates and seeds PostgreSQL,
backs up `pg_dump -Fc`, the config directory and every bucket object, simulates
loss by dropping the database, deleting the bucket and removing the config
directory, then restores all three and verifies the Alembic revision, per-table
row counts/checksums, constraints/extensions, config and bucket digests,
encrypted-secret decryption (plus wrong-key failure), boots the API and checks
`/health`, `/readyz` and restored API/resource reads. It requires a disposable
`*_test*` database URL and a loopback S3 endpoint (the drill deletes and
recreates its uniquely named scratch bucket), creates and drops uniquely named
scratch databases and verifies cleanup. Missing prerequisites fail closed with
exit code 2 (never a silent skip); `--report` writes a sanitized JSON report
carrying the script hash and git revision. The earlier DT9 scratch drill
re-proved the same manual procedure with Postgres containers only (see
`docs/architecture.md` §Restore drill).

Unsupported storage paths in the automated drill: raw `pgdata` volume snapshots
(the procedure uses logical `pg_dump`/`pg_restore`), the derived `workcache`
volume, Valkey queue/lock state (durable jobs live in PostgreSQL), provider-native
bucket snapshots/versioning/object-lock features (the drill backs up and restores
object bytes through the S3 API, so operators still need a provider-consistent
bucket backup/snapshot mechanism), and bootstrap secrets not derived from
`DOSSIER_SETTINGS_KEY` (for example the PostgreSQL password and
`DOSSIER_EDITOR_TOKEN_SECRET`; back up `DOSSIER_SETTINGS_KEY` separately, while
the OIDC state-cookie key travels in the config directory). Local upload staging
is ephemeral and never backed up; legacy `/config` archive files are copied
verbatim but not re-imported once `legacy_imported_at` is set. Automated backup
scheduling (pgBackRest, restic) is deferred; do not assume a scheduler exists.

HNSW indexes are built after bulk loads when possible. `maintenance_work_mem` and
`max_parallel_maintenance_workers` are operator knobs, not application settings.

## Verification

The check list lives in one place only: the Verification section of
[AGENTS.md](../AGENTS.md#verification), which is the single source of truth for the
local commands and mirrors every CI gate. Run that list; do not maintain a second copy
here.

With the stack up, the editor served by the API is a quick smoke test (no browser needed):

```bash
curl -sI http://127.0.0.1:8000/editor/ | grep -iE 'content-security|content-type|cache-control|x-frame-options'
# frame-ancestors 'self'; no X-Frame-Options; text/html; no-cache; no COOP/COEP
curl -sI http://127.0.0.1:8000/editor/filmcraft_web_bg.wasm | grep -iE 'content-type|cache-control'
# application/wasm; immutable
curl -s -o /dev/null -w '%{http_code} %{redirect_url}\n' 'http://127.0.0.1:8000/host/?episode=00000000-0000-0000-0000-000000000000'
# 307 to /ui/episodes/<uuid>/editor (bookmark compat; /host/ serves no files)
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/host/   # 404: no episode id
```

The API dev image contains `tests/` and `.importlinter`, so every check also runs inside the
container with `docker compose ... exec api uv run <command>`. The runtime image stays lean (no
tests).

### Web API codegen

`web/src/api/openapi.json` is exported from the FastAPI app and `web/src/api/schema.d.ts` is
generated from it. The generator lives in its own `web/codegen` workspace
(`openapi-typescript@7.13.0` pinned, with its own TypeScript 5.x) because the web app's TypeScript 7
is outside the generator's peer range. Install it once and commit the lockfile:

```bash
cd web/codegen && npm ci
```

After that both commands run offline (the scripts only execute the installed binary):

```bash
uv run python tools/export_openapi.py        # refresh openapi.json from app.main
cd web && pnpm run gen:api                   # regenerate schema.d.ts
cd web && pnpm run check:api                 # regenerate into a temp dir and diff
```

`pnpm_config_offline=true pnpm run gen:api` also succeeds with no network access.
`tools/export_openapi.py --check-types` runs the same pinned generator against the live schema
rendered from `app.main` (into a temp dir) and diffs the result with the committed
`web/src/api/schema.d.ts`; `pnpm run check:api` regenerates from the committed
`web/src/api/openapi.json` and diffs that. The two inputs match whenever `--check` passes, but
they are not the same check: `--check-types` also catches a stale `schema.d.ts` after a codegen
change, while `check:api` is the offline one. `--check` (JSON freshness) needs no Node.
Deterministic OpenAPI JSON rendering/freshness, path selection, schema pruning and
operation-ID/security validation come from the exact-pinned dev dependency
`quoin-devtools` (`quoin_devtools.openapi`); the app bootstrap, public contract policy,
runtime security decoration and TypeScript codegen stay host-owned. The independent
`clients/python` project pins the same package in its dev group: its model codegen,
contract checks and wheel inspection delegate generic helpers to
`quoin_devtools.client`/`openapi` while keeping Dossier's generator options, operation
registry, contract policies and wheel CLI.
