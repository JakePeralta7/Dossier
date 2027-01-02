# AGENTS.md

## Purpose

Dossier is a self-hosted workshop for building a show's roster: ingest masters, detect faces/voices, human mapping, measurement, producing a seeded roster, calibrated thresholds and ONNX weights, and exporting a Dossier-owned roster bundle for downstream consumers. One FastAPI process serves a built React SPA, with arq workers, Postgres/pgvector and Valkey; Compose is the only supported runtime. See [docs/architecture.md](docs/architecture.md), [README.md](README.md) and [docs/README.md](docs/README.md).

## Repository layout

Artifact map: [README.md](README.md#artifact-map). Key areas:

- `app/` - deployable FastAPI package (`app/main.py`; `python -m app`); layers `app/api -> app/services -> app/repositories -> app/models -> app/db`, plus `app/core`, `app/queue`, `app/detect`, `app/embed`, `app/storage`, `app/checks.py`.
- `alembic/` + `alembic.ini` - synchronous Alembic (DDL role); `alembic/env.py` reads `DOSSIER_MIGRATION_DATABASE_URL` or `DOSSIER_DATABASE_URL`.
- `training/` - separate PyTorch/pip env; never imported by `app/` (`.importlinter`); see `training/AGENTS.md`.
- `web/` - React 19 + Vite SPA; `web/codegen` generates `web/src/api/schema.d.ts`; `web/icons` is a pinned submodule; see `web/AGENTS.md`.
- `clients/python/` - independent `dossier-client` uv project (own manifest/lockfile/tests/CI; not a workspace member); see `clients/python/AGENTS.md`.
- `mcp/dossier-mcp/` - independent stdio `dossier-mcp` uv project over `dossier-client` (own manifest/lockfile/tests/CI; read-only default); see `mcp/dossier-mcp/AGENTS.md`.
- `docker/` - shared-context images (`api`, `worker`, `train`, `filmcraft`, `dossier-mcp`) as `docker/<service>.Dockerfile` + matching `docker/<service>.Dockerfile.dockerignore`, `docker/postgres/` init SQL, `docker/train-entrypoint.sh`.
- `compose.yaml` + overlays `compose.override.yaml` (local-dev, auto-loaded), `compose.test.yaml` (publishes Postgres, creates `dossier_test`), `compose.storage.yaml` (binds volumes under `DOSSIER_DATA_HOST`); production passes `-f compose.yaml`.
- `tools/` CI generators; `tests/` Postgres-backed; `docs/` topic docs; `contracts/` public API (`openapi-v1.json`, `README.md`).

## Commands

Backend (dev deps are the `dev` extra in `pyproject.toml`):

```bash
uv sync --extra dev
uv run python -m app                 # or: uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q -m "not slow"       # needs Postgres, see Verification and docs/test-suite-health.md
```

Frontend (from `web/`, pnpm; full commands in `web/AGENTS.md`): `pnpm install --frozen-lockfile`; dev/build/typecheck/lint/test via `pnpm run <script>`.

### Verification

Run before committing backend changes (single source of truth; CI mirrors each gate):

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
# ADR 0023 suite-health ratchets (docs/test-suite-health.md; PR lane excludes
# pytest.mark.slow; the slow lane runs separately in CI's nightly workflow):
uv run coverage run --branch --source=app -m pytest -q -m "not slow" --junitxml=pytest-report.xml
uv run python tools/check_runtime_budget.py pytest-report.xml
uv run python tools/check_diff_coverage.py
uv run python tools/check_test_suite.py
uv run pytest -q -m slow
# OpenAPI breaking-change gate (digest-pinned image as in CI):
git show origin/main:web/src/api/openapi.json > base-openapi.json
docker run --rm -v "$PWD:/work" -w /work tufin/oasdiff:v1.45.0@sha256:735f2507ec8d680b28d4d156b1d6597165b7100bbad077c01e3c2bc8f39c4831 breaking --fail-on WARN base-openapi.json web/src/api/openapi.json
rm -f base-openapi.json
# Dependency audit (CI dependency-audit job):
uv export --frozen --no-dev --no-emit-project --format requirements-txt --hashes --output-file requirements.lock
uvx pip-audit==2.10.1 --require-hashes --disable-pip --strict --progress-spinner off -r requirements.lock
rm -f requirements.lock
# Secret scan (CI secret-scan job; POSIX shell):
docker run --rm -v "$PWD:/repo" zricethezav/gitleaks:latest@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f detect --source /repo --redact --verbose
```

Tests always use Postgres (never SQLite); disposable host test DB. `tests/conftest.py`
guards the configured test database through `quoin_devtools.pytest_helpers`: the
name must contain `_test` (the unset-env container default is `dossier_test`),
and `DOSSIER_TEST_ALLOW_DESTRUCTIVE=1` is only for an explicitly disposable
non-`_test` name:

```bash
export POSTGRES_TEST_PORT=55433
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml up -d postgres
export DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
# PowerShell: $env:POSTGRES_TEST_PORT='55433'; $env:DOSSIER_TEST_DATABASE_URL='...'
uv run pytest -q
docker compose -p dossier-test -f compose.yaml -f compose.override.yaml -f compose.test.yaml down -v
```

Always pass `-p dossier-test` (`compose.yaml` pins `name: dossier`; rationale: [docs/development.md](docs/development.md#local-verification-notes)).

Frontend checks (from `web/`, identical to CI frontend job): `pnpm run typecheck`, `pnpm run lint`, `pnpm run check:tokens`, `pnpm run check:contrast`, `pnpm run check:icons`, `pnpm run test`, `pnpm run build`, `pnpm run check:bundle`.

Real-backend E2E gate (CI `e2e` job; requires a disposable Postgres, a reachable Valkey through `DOSSIER_VALKEY_URL`, `pnpm run build` and `pnpm exec playwright install chromium` in `web/`):

```bash
export DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
export DOSSIER_VALKEY_URL='redis://127.0.0.1:6379/0'
uv run --no-sync python tools/e2e/run_real_journey.py
cd web && pnpm run test:e2e:320   # mocked responsive checks
```

Real backup/restore round-trip drill (CI `backup-restore` job; requires a disposable Postgres, a reachable Valkey through `DOSSIER_VALKEY_URL`, a loopback S3-compatible object store and `pg_dump`/`pg_restore` on PATH or a Postgres client image):

```bash
export DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test'
export DOSSIER_VALKEY_URL='redis://127.0.0.1:6379/0'
export DOSSIER_DRILL_S3_ENDPOINT_URL='http://127.0.0.1:9000'   # loopback only
export DOSSIER_DRILL_S3_ACCESS_KEY='<drill-access-key>'        # env only, never argv
export DOSSIER_DRILL_S3_SECRET_KEY='<drill-secret-key>'
uv run --no-sync python tools/backup_restore/run_drill.py \
  --pg-docker-image 'pgvector/pgvector:1.0.0-pg19@sha256:982950097fbc56a7e66f3e2a064d767c7421bd58cf879d9ea1e4be403e2bb837'
```

CI-only jobs (no pinned local equivalent): `osv` (SHA-pinned `osv-scanner-action`) and `dependency-review` (PR only). Local-only (never CI gates): dev servers and `gen:api`/`check:api` (CI proves freshness via `export_openapi.py --check-types`). CI installs with `uv sync --frozen --extra dev` after `uv lock --check`.

## Conventions

- Respect layers (`docs/architecture.md`, `.importlinter`): routers never touch sessions/`select()`; services own transactions and never import `fastapi`; repositories never commit/raise HTTP errors; models import only `app.db.base`, `app.models.registry`, SQLAlchemy.
- Backends and tasks register through `app/core/registry.py` (`register()`); no `if kind == "..."` dispatch chains.
- Model change -> new Alembic revision -> review -> `upgrade head`. Applied revisions are never edited. Migrations are synchronous against `Base.metadata`.
- Every API error uses the single `ErrorOut` shape (`app/api/schemas/errors.py`); routers document real statuses with `responses=errors(...)`.
- No env file; the app never reads one. Config is split (ADR 0009): env-only bootstrap vs UI-owned runtime settings in PostgreSQL (migration `0025`; `/settings`, `/api/settings`); first-run `/setup`. Never commit, print, or log secrets/tokens/DSNs. OIDC auth defaults OFF, UI-configured, fails closed ([docs/authentication.md](docs/authentication.md)).
- Ruff `line-length = 100`, target `py314`; mypy Python 3.14 with `check_untyped_defs` and pydantic plugin.
- `@jakeperalta7/ui-components` is exact-pinned and consumed as source; `web/icons` is a deliberately updated git submodule committed as a new pin. Frontend error-envelope tests use shared `test/errorEnvelopes`; `web/src/test/error-envelopes.contract.json` stays for backend `ErrorOut` validation.
- Catalog metadata is read-only at `GET /api/catalog` (composition `PluginCatalog`). `web/src/core/jobKinds.generated.ts` comes from `uv run python tools/export_job_kinds.py` (freshness: `tests/test_catalog_unification.py`; run the tool after changing registered tasks); labels/icons stay in `web/src/core/jobKinds.tsx`.
- Never hand-edit generated code; regenerate with the documented tool and keep CI freshness gates green. Keep docs links repo-relative/portable (no absolute host paths) and files UTF-8 without BOM/LF.

### Deliberate exceptions

- `web/icons` is a pinned git submodule (not a published package); `third_party/onnxruntime-shim/` is the tracked local source for `[tool.uv.sources]` (other `third_party/` content is runtime-only/ignored). Full path rules: [docs/development.md](docs/development.md).
- Toolchain deviations from the hub baseline, plus Dependabot/ecosystem-baseline notes, are in [docs/development.md](docs/development.md).
