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
uv run lint-imports
uv run ruff check app tools migrations
uv run python tools/export_openapi.py --check
cd web && npm run typecheck && npm run build && npm run lint:tokens
```

## Status

Milestone **M0 — scaffold and infrastructure** is in place: settings, FastAPI shell and security
headers, declarative base and mixins, the generic registry, Alembic scaffolding with no revision
yet, import-linter contracts, Compose topology, Dockerfiles, the SPA shell, OpenAPI export, and
docs. Feature endpoints, ORM models and migrations arrive with M1 onward.

Read [docs/architecture.md](docs/architecture.md), [docs/infra.md](docs/infra.md), and
[docs/data-governance.md](docs/data-governance.md) before extending the data layer.

## License

MIT. Third-party model and dataset licences are documented in `docs/data-governance.md`.
