# Infrastructure

Compose is the only runtime. Dev and prod are both built images; the API serves the compiled SPA.

## Topology

| Service | Image / Dockerfile | Role |
|---|---|---|
| `migrate` | `docker/api.Dockerfile`, `runtime` | one-shot `alembic upgrade head` + `app.checks --schema-only`, exits 0 |
| `api` | `docker/api.Dockerfile`, `runtime` | FastAPI + SPA on `:8000` |
| `worker` | `docker/worker.Dockerfile`, `runtime` | CPU jobs: probe, faces, ingest, export |
| `worker-gpu` | `docker/worker.Dockerfile`, `runtime` | diarization, ASD, embeddings |
| `train` | `docker/train.Dockerfile`, `runtime` | profile-gated fine-tuning |
| `postgres` | `pgvector/pgvector:0.8.7-pg19` | source of truth + vector search |
| `valkey` | `valkey/valkey:8-alpine` | queue, progress, locks, cache |

Only `api` publishes a port, bound to `${API_BIND_HOST:-127.0.0.1}:8000`. Postgres and Valkey stay
on the internal Compose network. `migrate` runs before `api`; both workers also depend on it.

Named volumes: `pgdata`, `valkeydata`, `datasets`, `models`, `runs`. `api` mounts `datasets`
read-only. Workers mount `datasets` and `models` read-write. Training additionally mounts `runs`.

`docker/postgres/init.sql` creates exactly three extensions: `vector`, `pg_trgm`, `citext`. It does
not create a test database; CI or a test-only init script creates `dossier_test`.

## Run

```bash
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.dev.yaml up --build
```

- UI: <http://localhost:8000/ui/>
- Liveness: <http://localhost:8000/health>
- Readiness: <http://localhost:8000/ready>

Stop and keep volumes:

```bash
docker compose -f compose.yaml -f compose.dev.yaml down
```

Remove volumes as well (destroys the database and datasets):

```bash
docker compose -f compose.yaml -f compose.dev.yaml down -v
```

## Configuration

Compose interpolates `${POSTGRES_PASSWORD}` and `${API_BIND_HOST}` from `.env`. The API reads
`DOSSIER_*` settings from `.env`. `.env.example` documents the runtime values. The migration URL
lives only in `.env.migrate` (see `.env.migrate.example`); the API environment must not contain it.

Key runtime settings:

- `DOSSIER_DATABASE_URL` — async psycopg URL, e.g.
  `postgresql+psycopg://dossier:${POSTGRES_PASSWORD}@postgres:5432/dossier`
- `DOSSIER_VALKEY_URL` — `redis://valkey:6379/0`
- `DOSSIER_FACE_BACKEND`, `DOSSIER_DIARIZER_BACKEND`, `DOSSIER_ASD_BACKEND`,
  `DOSSIER_VOICE_BACKEND` — registry keys resolved at startup
- `DOSSIER_MATCH_FLOOR`, `DOSSIER_MATCH_MARGIN`, `DOSSIER_ASD_*` — matching/ASD gates
- `DOSSIER_DATASETS_DIR`, `DOSSIER_MODELS_DIR`, `DOSSIER_RUNS_DIR`, `DOSSIER_EXPORTS_DIR` — data roots
- `DOSSIER_UPLOAD_DIR` — where multipart uploads are staged before moving into the datasets volume
  (defaults to `<system temp>/dossier-uploads`)

## Database roles

The preferred production shape has two roles:

- a DDL-capable migration role used only by `migrate` via `DOSSIER_MIGRATION_DATABASE_URL`;
- a runtime role with no `CREATE`/`ALTER` rights used by `api` and workers.

The development bootstrap creates one `dossier` superuser, so both URLs point at it in dev. Before
exposing or upgrading a non-empty production database, create the separate roles and move the
migration URL out of the API environment.

Migrations never run in the API process. The API can start while Postgres is briefly unavailable;
`/ready` reports dependency state instead of crashing.

## GPU (Windows / Docker Desktop)

- Host: Windows NVIDIA driver + Docker Desktop with the WSL 2 backend.
- Verify once:

  ```bash
  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
  ```

- Compose uses `deploy.resources.reservations.devices`; `NVIDIA_VISIBLE_DEVICES` must match the
  reserved card.
- One job per GPU: acquire `lock:gpu:0` in Valkey, heartbeat, release in `finally`.
- Use the named `datasets` volume, not an `E:\` bind mount. `E:` goes through virtiofs and is slow
  for multi-GB masters. If host access is required, use a WSL 2 path or a NAS share.
- Pin the `pytorch/pytorch` tag in `docker/train.Dockerfile` to the host driver's CUDA version.

## Backup and restore

Take a logical dump before applying a migration to a non-empty database:

```bash
docker compose -f compose.yaml -f compose.dev.yaml exec -T postgres \
  pg_dump -U dossier -d dossier -Fc > dossier-$(date +%Y%m%d-%H%M).dump
```

Restore into an empty database:

```bash
docker compose -f compose.yaml -f compose.dev.yaml stop api worker worker-gpu
docker compose -f compose.yaml -f compose.dev.yaml exec -T postgres \
  pg_restore -U dossier -d dossier --clean --if-exists < dossier-YYYYMMDD-HHMM.dump
docker compose -f compose.yaml -f compose.dev.yaml up -d
```

The `datasets`, `models` and `runs` volumes are separate backups. Masters are large and are not
inside Postgres; snapshot or sync those volumes with the storage system that owns them.

HNSW indexes are built after bulk loads when possible. `maintenance_work_mem` and
`max_parallel_maintenance_workers` are operator knobs, not application settings.

## Verification

```bash
uv run python -c "import app.main"
uv run lint-imports
uv run ruff check app tools migrations
uv run python tools/export_openapi.py --check
cd web && npm run typecheck && npm run build && npm run lint:tokens
docker compose -f compose.yaml -f compose.dev.yaml config
docker compose -f compose.yaml -f compose.dev.yaml build
```

In M1 and later the verification set adds `alembic check`, `app.checks --schema-only`, pytest and
mypy, all through the dev image.
