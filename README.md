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

Copy `.env.example` to `.env` and `.env.migrate.example` to `.env.migrate` before the first run.
Both files are gitignored. The Postgres password lives only in `secrets/postgres_password`
(gitignored): `postgres` reads it on first init and the API and workers receive it as a Compose
file secret instead of an environment value. Keep it mode 600 — it must be unreadable by other
users. Changing it later does not change an already-initialized database password; use
`ALTER ROLE`. The migration URL belongs only in `.env.migrate`.

If C: is small, keep Docker's volumes on another drive:

```bash
DOSSIER_DATA_HOST=D:/Dossier \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml up -d --build
```

To read masters in place from SMB or S3 instead of uploading them, see
[docs/storage.md](docs/storage.md). The UI exposes the configured roots and browses them; media
stays on the NAS while analysis and labels stay local.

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

Inside Compose, pass the test URL explicitly: app containers do not receive
`DOSSIER_TEST_DATABASE_URL`, and the `tests/conftest.py` default only matches the default dev
password:

```bash
docker compose -f compose.yaml -f compose.dev.yaml exec \
  -e DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test \
  api uv run pytest
```

## Status

All milestones are implemented end to end:

- **Scaffold and infrastructure** — Compose topology, Docker images, pgvector/Postgres 19,
  Valkey/arq, `/health` and a real `/ready`, security headers, SPA mount and CI-style checks.
- **Data foundation** — 14 typed ORM models, repositories, UnitOfWork, services, registries,
  Alembic revisions (including biometric FK indexes and null-safe job idempotency).
- **Ingest and playback** — bundle discovery, ffprobe, hashing, dedupe, dataset storage, range
  media streaming, multi-track speaker detection, and show/episode pages. Reference episodes can
  read read-only SMB/S3 mounts in place.
- **Detection** — YuNet face tracks and thumbnails, per-mic VAD + sherpa diarization,
  ERes2Net voiceprints, Light-ASD scoring, GPU locks, jobs, `/ws/jobs`, and the episode timeline.
- **Mapping and labels** — cluster ↔ person ↔ face-track mapping, confirmation, voiceprint
  enrollment, and confirmed-only RTTM/JSON label export. The review page supports inline person
  creation and cluster merges.
- **Evaluation and training** — DER, ID precision/recall/F1, ASD F1/mAP, a train-profile worker,
  vendored Light-ASD and 3D-Speaker recipes, voice threshold calibration, and a metrics page.
- **Pensieve export** — `show.db.seed` (people/seats/mics only), `thresholds.toml`, and weights;
  the seed is verified by importing it with Pensieve.

The automated acceptance suite runs without GPUs or model downloads: 238 tests pass with fakes and
synthetic media. Real model paths (YuNet/sherpa/ERes2Net) and a full Compose smoke were also
exercised locally; fine-tuning itself requires the show's dataset, the train image and a GPU.

Read [docs/architecture.md](docs/architecture.md), [docs/infra.md](docs/infra.md),
[docs/storage.md](docs/storage.md), and [docs/data-governance.md](docs/data-governance.md) before
extending the data layer.

## License

MIT. Third-party model and dataset licences are documented in `docs/data-governance.md`.
