# Dossier

The workshop where a show's roster is built: ingest the masters, detect the faces and voices, let
a human map them, measure the result, and only then fine-tune.

Dossier is a self-hosted FastAPI + Postgres/pgvector + Valkey service with a React SPA built into
the API image. It produces a seeded roster, calibrated thresholds, and ONNX weights for
[Pensieve](https://github.com/JakePeralta7/Pensieve); it is not an editor.

## Run

```bash
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.dev.yaml up --build
```

- UI: <http://localhost:8000/ui/>
- Health: <http://localhost:8000/health>
- Readiness: <http://localhost:8000/ready>

Copy `.env.example` to `.env` and `.env.migrate.example` to `.env.migrate` before the first run and
change `POSTGRES_PASSWORD`. Both files are gitignored. The migration URL belongs only in
`.env.migrate`.

## Develop

```bash
uv sync --extra dev
uv run uvicorn app.main:app --reload --port 8000   # JSON root when no UI build
cd web && npm install && npm run build             # writes web/dist
DOSSIER_UI_DIR=web/dist uv run uvicorn app.main:app --port 8000
```

Checks:

```bash
uv run alembic upgrade head
uv run alembic check
uv run python -m app.checks --schema-only
uv run pytest -q
uv run ruff check app tests tools migrations
uv run mypy app
uv run lint-imports
uv run python tools/export_openapi.py --check
uv run python tools/export_openapi.py --check-types   # needs a global openapi-typescript
cd web && npm run typecheck && npm run build && npm run lint:tokens
```

Tests always run against Postgres. From a host checkout, publish the database
with the test override and export the host URL:

```bash
docker compose -f compose.yaml -f compose.dev.yaml -f compose.test.yaml up -d postgres
$env:DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55432/dossier_test'
uv run pytest -q
```

Inside Compose, `docker compose -f compose.yaml -f compose.dev.yaml exec api uv run pytest`
needs no override: `tests/conftest.py` defaults to `postgres:5432`.

## Status

Milestones **M0 (scaffold)**, **M1 (data foundation)** and **M2 (ingest and playback)** are in
place: settings, FastAPI shell with `/health` and a real `/ready` probe of Postgres and Valkey,
the 14-table ORM and repositories, Alembic revisions `0001_initial` and
`0002_biometric_fk_indexes`, import-linter contracts, the arq worker settings stub, Compose
topology, the SPA shell with show/episode pages, dataset ingest and range media playback, OpenAPI
export, and docs.

Detection, mapping, evaluation and fine-tuning arrive with M3 onward. The worker settings module
starts with an empty task registry; M3 registers the first tasks.

Read [docs/architecture.md](docs/architecture.md), [docs/infra.md](docs/infra.md), and
[docs/data-governance.md](docs/data-governance.md) before extending the data layer.

## License

MIT. Third-party model and dataset licences are documented in `docs/data-governance.md`.
