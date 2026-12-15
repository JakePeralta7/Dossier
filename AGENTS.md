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
pnpm run test      # vitest run
pnpm run check:tokens
pnpm run check:contrast
pnpm run gen:api   # regenerates schema.d.ts from the exported OpenAPI
pnpm run check:api
```

## Verification

Run these before committing backend changes (all verified against the
repo's own `pyproject.toml` tool config):

```bash
uv run ruff check app tests tools migrations training
uv run ruff format --check app tests tools
uv run mypy app
uv run mypy training/dossier_training
uv run lint-imports
uv run python tools/export_openapi.py --check
uv run python tools/export_openapi.py --check-types
# OpenAPI breaking-change gate (same digest-pinned image as CI): extract the
# base spec for the ref you are comparing against (e.g. origin/main, or the
# merge-base of your PR base), then run oasdiff locally and delete the temp file.
git show origin/main:web/src/api/openapi.json > base-openapi.json
docker run --rm -v "$PWD:/work" -w /work tufin/oasdiff:v1.45.0@sha256:735f2507ec8d680b28d4d156b1d6597165b7100bbad077c01e3c2bc8f39c4831 breaking --fail-on WARN base-openapi.json web/src/api/openapi.json
rm -f base-openapi.json
```

Tests always run against Postgres (never SQLite). From a host checkout,
publish the test database and point the suite at it:

```bash
docker compose -f compose.yaml -f compose.dev.yaml -f compose.test.yaml up -d postgres
# PowerShell: $env:DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55432/dossier_test'
uv run pytest -q
```

Frontend checks (from `web/`): `pnpm run typecheck`, `pnpm run check:tokens`,
`pnpm run check:contrast`, `pnpm run build`.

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
- There is no env file and the app never reads one: background knobs are
  environment variables (defaults in `app/config.py`); operator S3
  settings persist via the setup wizard on the `config` volume. Never
  commit secrets.
- Ruff: `line-length = 100`, target `py314` (`pyproject.toml`). Mypy:
  Python 3.14, `check_untyped_defs`, pydantic plugin.

## Shared consumption

- `web/ui-components` and `web/icons` are git submodules consumed as
  source: `@ui` aliases to `web/ui-components/src` in `web/vite.config.ts`,
  and a Vite plugin serves/emits the SVGs from `web/icons` (a same-named
  file in `web/public` wins locally).
- Both are committed as gitlinks. Update deliberately, e.g.
  `git submodule update --remote web/icons`, then commit the new pin.
