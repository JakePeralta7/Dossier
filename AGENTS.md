# AGENTS.md

## Purpose

Dossier is a self-hosted workshop where a show's roster is built: ingest
masters, detect faces/voices, human mapping, measurement. It produces a
seeded roster, calibrated thresholds and ONNX weights (consumed by the
external Pensieve project). It is a single FastAPI process serving a built
React SPA, with arq workers, Postgres/pgvector and Valkey; Compose is the
only supported runtime. See [docs/architecture.md](docs/architecture.md) for
the design and [README.md](README.md) for the quickstart; longer docs live
under [docs/](docs/README.md).

## Repository layout

- `app/` - deployable Python package (`app/main.py`; `python -m app` runs
  uvicorn). Layers: `app/api` -> `app/services` -> `app/repositories` ->
  `app/models` -> `app/db`, plus `app/core`, `app/queue`, `app/detect`,
  `app/embed`, `app/storage`, `app/checks.py`.
- `alembic/` + `alembic.ini` - synchronous Alembic environment and revisions
  (DDL role); `alembic/env.py` reads `DOSSIER_MIGRATION_DATABASE_URL` or
  `DOSSIER_DATABASE_URL`.
- `training/` - separate PyTorch/pip environment (`training/pyproject.toml`);
  never imported by `app/` (enforced by `.importlinter`). See
  `training/AGENTS.md`.
- `web/` - React 19 + Vite SPA (`web/src`); codegen workspace in
  `web/codegen` turns the exported OpenAPI into `web/src/api/schema.d.ts`;
  `web/icons` is a pinned git submodule. See `web/AGENTS.md`.
- `clients/python/` - independent `dossier-client` uv project (own manifest,
  lockfile, tests and CI job; never a uv workspace member). See
  `clients/python/AGENTS.md`.
- `mcp/dossier-mcp/` - independent stdio `dossier-mcp` uv project over
  `dossier-client` (own manifest, lockfile, tests and CI job; read-only by
  default). See `mcp/dossier-mcp/AGENTS.md`.
- `docker/` - shared-root-context images: `docker/<service>.Dockerfile` for
  `api`, `worker`, `train`, `filmcraft`, `dossier-mcp`, each with a matching
  `docker/<service>.Dockerfile.dockerignore`; `docker/postgres/` holds DB init
  SQL and `docker/train-entrypoint.sh` the train entrypoint.
- `compose.yaml` (runtime stack) plus purpose overlays `compose.override.yaml`
  (local-dev, auto-loaded), `compose.test.yaml` (publishes Postgres and creates
  `dossier_test`) and `compose.storage.yaml` (bind volumes under
  `DOSSIER_DATA_HOST`). Production commands pass `-f compose.yaml` explicitly.
- `tools/` - CI-wired generators and developer utilities; `tests/` -
  Postgres-backed tests; `docs/` - topic docs (`docs/README.md` index);
  `contracts/` - canonical public API contract (`contracts/openapi-v1.json`)
  and notes (`contracts/README.md`).

## Commands

Backend (dev dependencies are the `dev` extra in `pyproject.toml`):

```bash
uv sync --extra dev
uv run python -m app                 # or: uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q                     # needs Postgres, see Verification
```

Frontend (from `web/`, package manager pnpm; see `web/AGENTS.md`):

```bash
pnpm install --frozen-lockfile
pnpm run dev | build | typecheck | lint | test
pnpm run test:e2e:320                # Playwright 320px responsive suite (local-only)
pnpm run check:tokens | check:contrast | check:icons | check:bundle
pnpm run gen:api | check:api         # regenerates schema.d.ts from the exported OpenAPI
```

### Verification

Run these before committing backend changes (single source of truth for
local checks; CI mirrors each gate):

```bash
uv lock --check
uv run ruff check app tests tools alembic training
uv run ruff format --check app tests tools
uv run mypy app
uv run mypy training/dossier_training
uv run lint-imports
uv run python tools/export_openapi.py --check
uv run python tools/export_public_api.py --check
uv run python tools/export_openapi.py --check-types
# OpenAPI breaking-change gate (same digest-pinned image as CI): extract the
# base spec for the ref you are comparing against, then run oasdiff and delete it.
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
the test database in a separate disposable Compose project:

```bash
# Always pass -p dossier-test: compose.yaml pins `name: dossier`; -p gives a
# throwaway project with its own project-scoped pgdata volume on a distinct
# host port, creating `dossier_test` on a fresh volume.
export POSTGRES_TEST_PORT=55433
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml up -d postgres
export DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
# PowerShell: $env:POSTGRES_TEST_PORT='55433'; $env:DOSSIER_TEST_DATABASE_URL='...'
uv run pytest -q
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml down -v
```

Frontend checks (from `web/`, identical to the CI frontend job):
`pnpm run typecheck`, `pnpm run lint`, `pnpm run check:tokens`,
`pnpm run check:contrast`, `pnpm run check:icons`, `pnpm run test`,
`pnpm run build`, `pnpm run check:bundle`.

CI-only jobs (no pinned local equivalent): `osv` (the SHA-pinned
`osv-scanner-action` scanning lockfiles recursively) and `dependency-review`
(pull-request only). Local-only commands (never CI gates): dev servers
(`uv run python -m app`, `pnpm run dev`) and codegen helpers (`gen:api` /
`check:api`; CI proves the same freshness with
`export_openapi.py --check-types`). CI installs with
`uv sync --frozen --extra dev` after `uv lock --check`.

## Conventions

- Respect the layer graph in `docs/architecture.md`, enforced by
  import-linter (`.importlinter`): routers never touch sessions/`select()`,
  services own transaction boundaries and never import `fastapi`,
  repositories never commit or raise HTTP errors, models import only
  `app.db.base`, `app.models.registry` and SQLAlchemy.
- Backends and tasks register through `app/core/registry.py` (decorated
  `register()`); no `if kind == "..."` dispatch chains.
- Model change -> new Alembic revision -> review -> `upgrade head`. Applied
  revisions are never edited. Migrations are synchronous against
  `Base.metadata`.
- Every API error uses the single `ErrorOut` shape
  (`app/api/schemas/errors.py`); routers document real statuses with
  `responses=errors(...)`.
- No env file; the app never reads one. Configuration is split (ADR 0009):
  bootstrap env-only vs UI-owned runtime settings in PostgreSQL (migration
  `0025`), edited at `/settings` through `/api/settings`; first-run setup is
  `/setup`. Never commit secrets. OIDC auth is default OFF, UI-configured and
  fails closed when misconfigured; see
  [docs/authentication.md](docs/authentication.md).
- Ruff `line-length = 100`, target `py314`; mypy Python 3.14 with
  `check_untyped_defs` and pydantic plugin.
- `@jakeperalta7/ui-components` is an exact-pinned npm dependency consumed as
  source; `web/icons` is a git submodule updated deliberately and committed as
  a new pin. Frontend contract tests consume the shared `test/errorEnvelopes`
  table; `web/src/test/error-envelopes.contract.json` remains for the backend
  `ErrorOut` validation test.
- Backend catalog metadata is read-only at `GET /api/catalog`, projected from
  the composition `PluginCatalog` specs and registries. `web/src/core/jobKinds.generated.ts`
  is generated from the task catalog by `uv run python tools/export_job_kinds.py`;
  README/AGENTS CI gates do not run the CLI directly, the backend test suite pins
  freshness in `tests/test_catalog_unification.py` (run the tool after changing
  registered tasks). Presentation labels/icons remain in `web/src/core/jobKinds.tsx`.
- Never hand-edit generated code; regenerate with the documented tool and
  keep CI freshness gates green. Keep docs links repo-relative/portable (no
  absolute host paths) and files UTF-8 without BOM/LF.

### Deliberate exceptions

- `web/icons` is a pinned git submodule (not a published package).
- `third_party/onnxruntime-shim/` is a tracked local path source referenced by
  `[tool.uv.sources]` in `pyproject.toml`; other `third_party/` content is
  runtime-only and ignored (`secrets/` keeps only `.gitkeep`; `exports/`,
  `datasets/`, `runs/`, `models/` are gitignored).
- Toolchain deviations from the hub baseline: Python `3.14` (not `3.15`);
  Node `24` (not `26`); `pgvector/pgvector:1.0.0-pg19` (Postgres 19 + pgvector,
  not `18.x`); uv image `0.13` (not `0.13.7`); `training/` uses Python `>=3.11`,
  pip and `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` with its own
  Dependabot entry; `web/codegen` is an npm workspace pinned to TypeScript
  `5.9.3` / `openapi-typescript` `7.13.0` while `web/` uses pnpm `12.21.0` and
  TypeScript `^7.0.2`. Ecosystem baseline lives in hub
  `docs/toolchain-baseline.md`; Dependabot config is
  `.github/dependabot.yml` (no local `docs/toolchain.md` and no Renovate).
