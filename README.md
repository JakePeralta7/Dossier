# Dossier

The workshop where a show's roster is built: ingest the masters, detect the faces and voices, let
a human map them, measure the result, and only then fine-tune.

Dossier is a self-hosted FastAPI + Postgres/pgvector + Valkey service with a React SPA built into
the API image. It produces a seeded roster, calibrated thresholds, and ONNX weights for
[Pensieve](https://github.com/JakePeralta7/Pensieve); it is not an editor.

## Run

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

Then open <http://localhost:8000> (you land on the wizard) and retrieve the one-time setup
token:

```bash
docker compose exec api cat /config/setup.token
```

Enter the token plus your S3 endpoint/bucket/region/addressing and access keys in the wizard
and complete setup. The key pair is written mode-600 onto the config volume — never as
environment values and never committed anywhere. `postgres` reads `secrets/postgres_password`
(gitignored) on first init and the API and workers receive it as a Compose file secret.
Changing it later does not change an already-initialized database password; use `ALTER ROLE`.

- UI: <http://localhost:8000/ui/> (the wizard until setup completes)
- Health: <http://localhost:8000/health> (always 200, including during setup)
- Readiness: <http://localhost:8000/readyz> (503 `{"setup_complete": false}` until setup
  completes; afterwards also 503 until the live S3 config is configured, then the same
  dependency checks as `/ready`)

Background knobs (backends, thresholds, pool sizes) are **environment variables**, not a
file: set them in the host shell and Compose interpolates them into `x-app-env` with the
defaults from `app/config.py`, or set them per service in a local Compose override. The
operator S3/media-root settings normally come from the wizard-written persisted file;
`DOSSIER_S3_*` / `DOSSIER_MEDIA_ROOTS*` environment variables override it when set
(env > persisted > defaults). See [docs/infra.md](docs/infra.md#configuration).

If C: is small, keep Docker's volumes on another drive:

```bash
DOSSIER_DATA_HOST=D:/Dossier \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml up -d --build
```

To import masters from SMB or S3 media roots instead of uploading them, see
[docs/storage.md](docs/storage.md). The UI exposes the configured roots and browses them
(root browsing itself still works); masters are PUT into the bucket on conversion
(unconverted reference rows fail visibly on the missing bucket object until imported or
re-ingested), while analysis and labels live in the bucket workspace.

## Develop

```bash
uv sync --extra dev
# Host runs ALWAYS boot in setup mode until first-run setup completes: setting
# DOSSIER_S3_* env vars alone does not complete setup (setup_complete reads
# only the persisted marker). Point DOSSIER_CONFIG_DIR at a writable directory
# first - on Windows the default config dir is C:\config, which token/marker
# writes usually cannot use - then either complete the wizard once (it writes
# <config_dir>/settings.json, the marker, and the key files; the one-time
# token is at <config_dir>/setup.token) or write that settings.json yourself
# with a setup_completed_at marker, as tests/conftest.py does for the suite.
# See docs/storage.md#first-run-setup-wizard-phase-3b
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
  media streaming, multi-track speaker detection, and show/episode pages. Masters created from
  read-only SMB/S3 roots are imported into the bucket at creation; not-yet-converted reference
  rows fail visibly until imported/re-ingested.
- **Detection** — YuNet face tracks and thumbnails, per-mic VAD + sherpa diarization,
  ERes2Net voiceprints, Light-ASD scoring, GPU locks, jobs, `/ws/jobs`, and the episode timeline.
- **Mapping and labels** — cluster ↔ person ↔ face-track mapping, confirmation, voiceprint
  enrollment, and confirmed-only RTTM/JSON label export. The review page supports inline person
  creation and cluster merges.
- **Evaluation and training** — DER, ID precision/recall/F1, ASD F1/mAP, a train-profile worker,
  vendored Light-ASD and 3D-Speaker recipes, voice threshold calibration, and a metrics page.
- **Pensieve export** — `show.db.seed` (people/seats/mics only), `thresholds.toml`, and weights;
  the seed is verified by importing it with Pensieve.

The automated acceptance suite runs without GPUs or model downloads, with fakes and
synthetic media. Real model paths (YuNet/sherpa/ERes2Net) and a full Compose smoke were also
exercised locally; fine-tuning itself requires the show's dataset, the train image and a GPU.

Read [docs/architecture.md](docs/architecture.md), [docs/infra.md](docs/infra.md),
[docs/storage.md](docs/storage.md), and [docs/data-governance.md](docs/data-governance.md) before
extending the data layer.

## License

MIT. Third-party model and dataset licences are documented in `docs/data-governance.md`.
