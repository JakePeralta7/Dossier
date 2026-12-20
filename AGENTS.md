# AGENTS.md

## Purpose

Dossier is a self-hosted workshop where a show's roster is built: ingest
masters, detect faces/voices, human mapping, measurement. It produces a
seeded roster, calibrated thresholds and ONNX weights (consumed by the
external Pensieve project). It is a single FastAPI process serving a built
React SPA, with arq workers, Postgres/pgvector and Valkey; Compose is the
only supported runtime. See `docs/architecture.md` for the full design and
`README.md` for run/develop instructions.

## Repository layout

- `app/` — Python package (`app/main.py`, `app/__main__.py` runs
  `uvicorn app.main:app`). Layers: `app/api` → `app/services` →
  `app/repositories` → `app/models` → `app/db`, plus `app/core`,
  `app/queue`, `app/detect`, `app/embed`, `app/storage`, `app/checks.py`.
- `training/` — separate PyTorch environment (`training/pyproject.toml`);
  never imported by `app/` (enforced by `.importlinter`).
- `web/` — React 19 + Vite SPA (`web/src`); codegen workspace in
  `web/codegen` turns the exported OpenAPI into `web/src/api/schema.d.ts`.
- `clients/python/` — the independent `dossier-client` uv project (own
  `pyproject.toml`, `uv.lock`, `.venv` and CI job; never a uv workspace
  member). See `clients/python/AGENTS.md`.
- `mcp/dossier-mcp/` — the independent `dossier-mcp` stdio MCP server over
  `dossier-client` (own `pyproject.toml`, `uv.lock`, `.venv` and CI job;
  never a uv workspace member; read-only by default). See
  `mcp/dossier-mcp/AGENTS.md`.
- `migrations/` — Alembic environment and revisions (sync, DDL role).
- `docker/` — API, worker, training and FilmCraft Dockerfiles
  (`api.Dockerfile`, `worker.Dockerfile`, `train.Dockerfile`,
  `filmcraft.Dockerfile`); `docker/postgres/` holds DB init SQL.
- `compose.yaml` plus overlays `compose.dev.yaml`, `compose.test.yaml`
  (publishes Postgres and creates `dossier_test`), `compose.storage.yaml`.
- `tools/` — developer tools (OpenAPI export); `tests/` — Postgres-backed
  tests; `docs/` — architecture/infra/storage/governance docs.

## Commands

Backend (dev dependencies are the `dev` extra in `pyproject.toml`):

```bash
uv sync --extra dev
uv run python -m app                 # or: uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q                     # needs Postgres, see Verification
```

Frontend (from `web/`):

```bash
pnpm install --frozen-lockfile   # package manager is pnpm (see packageManager)
pnpm run dev
pnpm run build     # tsc -b && vite build
pnpm run typecheck
pnpm run lint
pnpm run test      # vitest run
pnpm run test:e2e:320  # Playwright 320px responsive suite (local-only; `pnpm exec playwright install chromium` once)
pnpm run check:tokens
pnpm run check:contrast
pnpm run check:icons
pnpm run check:bundle   # bundle budget, after build (as in CI)
pnpm run gen:api   # regenerates schema.d.ts from the exported OpenAPI
pnpm run check:api
```

## Verification

Run these before committing backend changes (all verified against the
repo's own `pyproject.toml` tool config):

```bash
uv lock --check
uv run ruff check app tests tools migrations training
uv run ruff format --check app tests tools
uv run mypy app
uv run mypy training/dossier_training
uv run lint-imports
uv run python tools/export_openapi.py --check
uv run python tools/export_public_api.py --check
uv run python tools/export_openapi.py --check-types
# OpenAPI breaking-change gate (same digest-pinned image as CI): extract the
# base spec for the ref you are comparing against (e.g. origin/main, or the
# merge-base of your PR base), then run oasdiff locally and delete the temp file.
git show origin/main:web/src/api/openapi.json > base-openapi.json
docker run --rm -v "$PWD:/work" -w /work tufin/oasdiff:v1.45.0@sha256:735f2507ec8d680b28d4d156b1d6597165b7100bbad077c01e3c2bc8f39c4831 breaking --fail-on WARN base-openapi.json web/src/api/openapi.json
rm -f base-openapi.json
# Dependency audit (CI dependency-audit job, same pinned tool locally):
uv export --frozen --no-dev --no-emit-project --format requirements-txt --hashes --output-file requirements.lock
uvx pip-audit==2.10.1 --require-hashes --disable-pip --strict --progress-spinner off -r requirements.lock
rm -f requirements.lock
# Secret scan (CI secret-scan job; digest-pinned image, POSIX shell):
docker run --rm -v "$PWD:/repo" zricethezav/gitleaks:latest@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f detect --source /repo --redact --verbose
```

Tests always run against Postgres (never SQLite). From a host checkout, run
the test database in a separate disposable Compose project and point the
suite at it:

```bash
# Always pass -p dossier-test: compose.yaml pins `name: dossier`, so without
# -p this reuses the live project's postgres container and its shared
# `pgdata` volume (the naive route recreates the live container; the volume
# and its data are preserved, and test data stays confined to the isolated
# `dossier_test` database — never the live `dossier` database). With
# -p dossier-test you get a throwaway project with its own project-scoped
# `pgdata` volume on a distinct host port; on that fresh volume the
# entrypoint runs init.sql + test-init.sql, creating `dossier_test`.
export POSTGRES_TEST_PORT=55433
docker compose -p dossier-test -f compose.yaml -f compose.dev.yaml -f compose.test.yaml up -d postgres
export DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
# PowerShell: $env:POSTGRES_TEST_PORT='55433'; $env:DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
uv run pytest -q
# Tear down the disposable database and its volume when done:
docker compose -p dossier-test -f compose.yaml -f compose.dev.yaml -f compose.test.yaml down -v
```

Frontend checks (from `web/`, identical to the CI frontend job):
`pnpm run typecheck`, `pnpm run lint`, `pnpm run check:tokens`,
`pnpm run check:contrast`, `pnpm run check:icons`, `pnpm run test`,
`pnpm run build`, `pnpm run check:bundle`.

CI also runs two jobs with no pinned local equivalent, listed here so
this block names every CI gate: `osv` (the SHA-pinned osv-scanner-action
scanning the lockfiles recursively) and `dependency-review`
(pull-request only; compares dependency changes against the PR base).
Both are CI-only by construction; the dependency-audit and secret-scan
jobs above carry their exact pinned commands locally.

Local-only commands (in Commands above, never CI gates): the dev servers
(`uv run python -m app`, `pnpm run dev`) and the codegen helpers
(`pnpm run gen:api` / `pnpm run check:api`, which need a one-time
`npm ci` in `web/codegen/`; CI proves the same freshness with
`export_openapi.py --check-types` instead). CI installs backend
dependencies with `uv sync --frozen --extra dev` after `uv lock --check`;
the unfrozen `uv sync --extra dev` in Commands is the local dev setup.

## Conventions

- Respect the layer graph in `docs/architecture.md`, enforced by
  import-linter (`.importlinter`): routers never touch sessions/`select()`,
  services own transaction boundaries and never import `fastapi`,
  repositories never commit or raise HTTP errors, models import only
  `app.db.base`, `app.models.registry` and SQLAlchemy.
- Backends and tasks register through the generic registries in
  `app/core/registry.py` (decorated `register()`); do not add
  `if kind == "..."` dispatch chains.
- Model change → new Alembic revision → review → `upgrade head`. Applied
  revisions are never edited. Migrations are synchronous against
  `Base.metadata`.
- Every API error uses the single `ErrorOut` shape
  (`app/api/schemas/errors.py`); routers document real statuses with
  `responses=errors(...)`.
- There is no env file and the app never reads one. Configuration is split
  (ADR 0009): bootstrap env-only (DB DSN/password file, Valkey URL,
  `DOSSIER_SETTINGS_KEY`, pool/bind/paths, per-worker queue wiring) versus
  UI-owned runtime settings persisted in PostgreSQL (`settings_values`,
  encrypted `settings_secrets`, `settings_state` revision; migration `0025`)
  and edited at `/settings` through `/api/settings`. Legacy env,
  `settings.json` and secret files are imported once, names-only, and never
  override the store. First-run setup is the standalone `/setup` route.
  Never commit secrets.
- Optional OIDC auth is default OFF and configured in Settings
  (PostgreSQL; client secret encrypted with `DOSSIER_SETTINGS_KEY`).
  Disabled is a complete gate pass-through (DD1 unchanged); enabled but
  missing required settings fails closed (503 `auth_misconfigured` on
  protected API routes, WebSocket 1008), and the settings API rejects
  enabling it without issuer/client id/redirect URI. Persistence is
  `auth_users` (unique issuer+subject) and `auth_sessions` (sha256 token
  hash + CSRF token) added by migration `0024`; no local passwords and no
  roles. The state-cookie HMAC key is `<config_dir>/oidc_state.key` on the
  config volume. The Verification test-database route below is unchanged.
- Ruff: `line-length = 100`, target `py314` (`pyproject.toml`). Mypy:
  Python 3.14, `check_untyped_defs`, pydantic plugin.

## Shared consumption

- `@jakeperalta7/ui-components` is a pinned npm dependency (exact `2.0.0`
  in `web/package.json`, public registry, no install auth) consumed as
  source: `@ui` aliases to the installed package's `src` in
  `web/vite.config.ts`/`web/vitest.config.ts`, the Vite plugins come from
  its `tooling/`, and the token/contrast checks run its `scripts/`.
  `web/icons` remains a git submodule; a Vite plugin serves/emits the SVGs
  from it (a same-named file in `web/public` wins locally).
- `web/icons` is committed as a gitlink. Update it deliberately, e.g.
  `git submodule update --remote web/icons`, then commit the new pin.
  Updating ui-components is a `web/package.json` version pin plus
  `pnpm install` (commit the lockfile). Frontend error-contract tests
  consume the shared `test/errorEnvelopes` table; the local
  `web/src/test/error-envelopes.contract.json` remains only for the
  backend `ErrorOut` validation test.

## Toolchain baseline and exceptions

The ecosystem baseline is recorded in the hub's `docs/toolchain-baseline.md`
(XAPP-09/EAB-8). Dependency updates use Dependabot
(`.github/dependabot.yml`) with separate groups for `uv` (`/` and
`/mcp/dossier-mcp`), `pip` (`/training`), `npm` (`/web` and `/web/codegen`),
`docker` (`/docker` and `/mcp/dossier-mcp`),
`docker-compose`, `github-actions` and `submodules`; there is no Renovate
config and no local `docs/toolchain.md`.

Exceptions from the ecosystem baseline:

- `Python runtime`: CI and the images run Python `3.14`
  (`requires-python = ">=3.14"`), not the baseline `3.15`.
- `training/` is a separate pip ecosystem: Python `>=3.11` and a
  `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` image, tracked by its own
  Dependabot entry.
- `Node runtime`: CI and the image run Node `24`, not the baseline `26`.
- `PostgreSQL`: `pgvector/pgvector:1.0.0-pg19` (Postgres 19 + pgvector) for
  CI and Compose, not the baseline `18.x`.
- `uv image (Dockerfile)`: `0.13`, not the baseline `0.13.7`.
- `web/codegen` is an npm workspace (`package-lock.json`, `npm ci`) pinned to
  TypeScript `5.9.3` and `openapi-typescript` `7.13.0`, while `web/` uses pnpm
  12.21.0 and TypeScript `^7.0.2`; Dependabot tracks both npm directories.
