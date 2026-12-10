# Infrastructure

Compose is the only runtime. Dev and prod are both built images; the API serves the compiled SPA.

## Topology

| Service | Image / Dockerfile | Role |
|---|---|---|
| `migrate` | `docker/api.Dockerfile`, `runtime` | one-shot `alembic upgrade head` + `app.checks --schema-only`, exits 0 |
| `api` | `docker/api.Dockerfile`, `runtime` | FastAPI + SPA on `:8000` |
| `worker` | `docker/worker.Dockerfile`, `runtime` | CPU jobs: probe, faces, ingest, export, transcribe |
| `worker-gpu` | `docker/worker.Dockerfile`, `runtime` | diarization, ASD, embeddings |
| `filmcraft` | `docker/filmcraft.Dockerfile`, `runtime` | FilmCraft CLI jobs on the `edit` queue |
| `filmcraft-web` | `docker/filmcraft-web.Dockerfile` | FilmCraft 0.21.1 web editor + Dossier host page on nginx `:8001` |
| `train` | `docker/train.Dockerfile`, `runtime` | profile-gated fine-tuning |
| `postgres` | `pgvector/pgvector:0.8.7-pg19` | source of truth + vector search |
| `valkey` | `valkey/valkey:8-alpine` | queue, progress, locks, cache |

Every image is pinned by digest (`name:tag@sha256:...`); see [Image pinning](#image-pinning).

Only `api` and `filmcraft-web` publish a port: `api` is bound to
`${API_BIND_HOST:-127.0.0.1}:8000`, the browser editor to `127.0.0.1:8001`. Postgres and Valkey stay
on the internal Compose network. `migrate` runs before `api`; both workers also depend on it.
`docker/train.Dockerfile` exposes `dev` and `runtime` stages; `runtime` is the default, so the
profile-gated `train` service builds without a target override.

Named volumes: `pgdata`, `valkeydata`, `datasets`, `models`, `runs`, `uploads`, `exports`, `resources`,
`workcache`. Workers mount
`datasets`, `models`, `uploads` and `exports` read-write. Training additionally mounts `runs`. `uploads` is the
API/worker staging area (`DOSSIER_UPLOAD_DIR=/data/uploads`); it is separate from masters so large
multipart bodies never land on the image filesystem. The `filmcraft` worker mounts `datasets` and
`exports` read-write and `resources` read-only (plus configured media roots read-only); it never
mounts `models`, `uploads` or `runs`. `filmcraft-web` mounts no volume at all: it is static files
and a proxy, and everything it serves comes from the image or the API. The `workcache` volume
(Tier 2 working-set cache, derived/ephemeral - safe to wipe, never backed up) mounts read-write at
`/data/workcache` in `worker`, `worker-gpu` and `filmcraft` only: managed bucket masters materialize
there for subprocess jobs. Size it for the sum of the per-container caps (each container enforces
`DOSSIER_STORAGE_CACHE_MAX_BYTES` independently; 96 GiB at the 32 GiB default across the three
workers), or lower the cap per service. The API mounts no cache; it streams bucket objects.

`compose.storage.yaml` can bind every mutable volume under `DOSSIER_DATA_HOST`
(default `D:/Dossier`) when C: is small. Read-only SMB/S3 media roots are added
by `compose.smb.yaml` and `compose.s3.yaml`; they are mounted at `/media/...`
and listed through `DOSSIER_MEDIA_ROOTS`. See [storage.md](storage.md).

**Dataset write access:** the API can ingest synchronously and stage uploads, so `api` mounts
`datasets` **read-write**; the `ingest_episode` task gives the same path a worker-side option. A
future revision can restore `:ro` for the API once uploads are handed straight to a worker.
only.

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

The secret file is the single source of the Postgres password; `.env` no longer carries a plaintext `POSTGRES_PASSWORD`. It must be unreadable by other users (`chmod 600`). Changing the file later does **not** change an already-initialized database's password: use `ALTER ROLE dossier PASSWORD '...'` (and restart the app services) for that.

Object-store (s3) deployments also create the two key files before the first start: `secrets/s3_access_key` and `secrets/s3_secret_key`, mode 600, gitignored like the Postgres password. They are mounted only by the opt-in `compose.s3-storage.yaml`; local-only starts need no dummy S3 files. See [Secrets](#secrets).

Then:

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

`.env` is loaded by Compose for interpolation and by host-side processes through
pydantic-settings. It is also the operator's configuration source for app
containers: `compose.yaml`'s `x-app-env` anchor forwards every non-optional
runtime setting (with its `app/config.py` default) into `api`, `worker`,
`worker-gpu` and `train`, so a value set in `.env` reaches the app. It never
forwards `POSTGRES_PASSWORD`, `DOSSIER_TEST_DATABASE_URL` or
`DOSSIER_MIGRATION_DATABASE_URL`; the migration URL lives only in `.env.migrate`
(see `.env.migrate.example`). `.env.example` documents the values.

Optional settings that cannot accept an empty value are deliberately not
forwarded: `DOSSIER_VAD_MODEL_PATH`, `DOSSIER_VAD_ENERGY_FIXED_DB`,
`DOSSIER_MEDIA_ROOTS_FILE` and `DOSSIER_UI_DIR` (path fields would turn an
empty value into `Path(".")` instead of `None`, and the numeric one rejects an
empty string). Set them per service in a local Compose override, which is the
supported escape hatch:

```yaml
# compose.local.yaml
services:
  api:
    environment:
      DOSSIER_VAD_MODEL_PATH: /data/models/silero_vad.onnx
  worker:
    environment:
      DOSSIER_VAD_MODEL_PATH: /data/models/silero_vad.onnx
```

Key runtime settings:

- `DOSSIER_ENV` — `dev` or `prod`; `dev` runs the full startup schema check, `prod` does not
- `DOSSIER_DATABASE_URL` — async psycopg URL. Compose passes the password-free
  `postgresql+psycopg://dossier@postgres:5432/dossier`
- `DOSSIER_DATABASE_PASSWORD_FILE` — path to the Postgres password secret;
  `app/config.py` injects it into the DSN at startup
- `DOSSIER_VALKEY_URL` — `redis://valkey:6379/0`
- `DOSSIER_QUEUE_NAME` — arq queue for this worker (`cpu`, `gpu:0`, `edit`, `train`); Compose sets it per service
- `DOSSIER_FACE_BACKEND`, `DOSSIER_DIARIZER_BACKEND`, `DOSSIER_ASD_BACKEND`,
  `DOSSIER_VOICE_BACKEND`, `DOSSIER_VAD_BACKEND` — registry keys resolved at startup
- `DOSSIER_MATCH_FLOOR`, `DOSSIER_MATCH_MARGIN`, `DOSSIER_ASD_*` — matching/ASD gates
- `DOSSIER_DATASETS_DIR`, `DOSSIER_MODELS_DIR`, `DOSSIER_RUNS_DIR`, `DOSSIER_EXPORTS_DIR` — data roots
- `DOSSIER_RESOURCES_GC_GRACE_DAYS`, `DOSSIER_EXPORTS_RETENTION_DAYS` — the resource
  GC grace window (default 7 days) and export retention (default 30 days; `0` keeps every
  export) for the `gc_resources`/`gc_exports` maintenance jobs
- `DOSSIER_STORAGE_BACKEND_RESOURCES` — `local` (default) or `s3` for the show-resources
  root (Phase 1). `DOSSIER_STORAGE_BACKEND_DATASETS` — `local` (default) or `s3` for
  episode workspaces and managed masters (Phases 2/4). `DOSSIER_STORAGE_BACKEND_EXPORTS` —
  `local` (default) or `s3` for rendered exports, browser proxies and the Pensieve
  handoff (Phase 3). `DOSSIER_STORAGE_BACKEND_MODELS` / `DOSSIER_STORAGE_BACKEND_RUNS` —
  `local` (default) or `s3` for the models download cache and training runs (Phase 5).
  With any of them `s3`, `DOSSIER_S3_ENDPOINT_URL`, `DOSSIER_S3_BUCKET` and
  `DOSSIER_S3_REGION` (default `us-east-1`) select the external bucket and the key pair
  comes from the `DOSSIER_S3_ACCESS_KEY_FILE`/`DOSSIER_S3_SECRET_KEY_FILE` secrets,
  mounted by the opt-in `compose.s3-storage.yaml`. The GC sweeps are listing-based in
  `s3` mode and fail closed (zero deletes, path-free warning) on any listing or
  reference failure. See the Phase 5 section in [storage.md](storage.md)
- `DOSSIER_STORAGE_CACHE_DIR`, `DOSSIER_STORAGE_CACHE_MAX_BYTES` — the Tier 2
  working-set cache (Phase 4: managed masters in the datasets bucket,
  materialized locally for subprocess jobs). Defaults `/data/workcache` and
  32 GiB (two maximal 16 GiB uploads). The `workcache` volume mounts at the
  cache dir in the workers only, never the API. See
  [storage.md](storage.md#object-store-phase-4-managed-masters--working-set-cache)
- `DOSSIER_UPLOAD_DIR` — multipart staging; Compose sets `/data/uploads` on `api` and the workers
- `DOSSIER_FILMCRAFT_CLI_PATH`, `DOSSIER_FILMCRAFT_EXPECTED_VERSION`, `DOSSIER_FILMCRAFT_DATA_DIR` —
  the FilmCraft CLI binary, the version asserted at `edit` worker startup, and its writable data
  directory (defaults `/usr/local/bin/filmcraft-cli`, `0.21.1`, `/tmp/filmcraft`)
- `DOSSIER_CAPTIONS_FONT_SIZE`, `DOSSIER_CAPTIONS_MARGIN`, `DOSSIER_CAPTIONS_COLOR` — the caption
  track style the build applies (defaults `42`, `0.06` of the frame height, `#ffffff`); the font
  family comes from the show's font resource or FilmCraft's bundled fallback
- `DOSSIER_RENDER_STILL_TIMEOUT_S`, `DOSSIER_RENDER_MAX_STILLS` — one on-demand QC still's
  per-call time budget (default 60 s) and the most stills one render set may contain (default 8)
- `DOSSIER_EXPORT_TIMEOUT_S`, `DOSSIER_EXPORT_MAX_BYTES` — the export's inner deadline
  (default 3 h, inside the 4 h task timeout) and the size cap of a published deliverable
  (default 32 GiB)
- `DOSSIER_PROXY_MAX_WIDTH`, `DOSSIER_PROXY_CRF`, `DOSSIER_PROXY_AUDIO_BITRATE_K`,
  `DOSSIER_PROXY_TIMEOUT_S` - browser proxy bounds: at most 1280 px wide, x264 CRF 23,
  128 kbit/s AAC and 30 min per ffmpeg pass
- `DOSSIER_EDITOR_TOKEN_SECRET`, `DOSSIER_EDITOR_TOKEN_TTL_S` - the editor session
  capability: an optional HMAC secret (unset = a random process-local secret, so
  sessions end at restart) and the token lifetime (default 12 h). The token is a
  capability, not authentication, and is never logged.
- `DOSSIER_ASR_BACKEND`, `DOSSIER_ASR_MODEL_PATH`, `DOSSIER_ASR_HEBREW_MODEL_PATH`,
  `DOSSIER_ASR_LANGUAGE`, `DOSSIER_ASR_DEVICE`, `DOSSIER_ASR_MAX_CHARS_PER_CUE`,
  `DOSSIER_ASR_CPS`, `DOSSIER_ASR_SHERPA_ENCODER`/`_DECODER`/`_TOKENS` - local speech
  recognition for the `transcribe` task (defaults `faster-whisper`, the pinned
  multilingual snapshot, auto language, cpu, 42 characters per cue and 15 cps).
  A Hebrew show selects the Hebrew snapshot and `he`. See
  [models.md](models.md#speech-recognition).

Model paths default under `DOSSIER_MODELS_DIR`, but `x-app-env` passes them
explicitly. An explicit path wins over `app/config.py`'s `models_dir` rebase, so
change the model path variables too if you move `DOSSIER_MODELS_DIR`.

### Secrets

The Postgres password is a Compose file secret, not an environment value:

- `secrets/postgres_password` holds it (gitignored; `secrets/.gitkeep` keeps the directory). Keep it mode 600: it must be unreadable by other users.
- `postgres` mounts it and reads `POSTGRES_PASSWORD_FILE` on first init; `api`, `worker`, `worker-gpu` and `train` mount it at `/run/secrets/postgres_password`.
  `app/config.py` reads it through `DOSSIER_DATABASE_PASSWORD_FILE`, so
  `docker compose config` shows only the path. The train image uses a POSIX-sh
  entrypoint that writes a mode-600 pgpass file and exports `PGPASSFILE` because
  training code talks to psycopg directly instead of `app.config`.
- `migrate` receives only `.env.migrate` (the DDL credential); it never sees `.env`.
- The single shared object-store key pair is also a pair of Compose file secrets:
  `secrets/s3_access_key` and `secrets/s3_secret_key` (gitignored, mode 600). The base
  `compose.yaml` mounts **no** S3 secret, so local-only starts need no dummy files; the
  opt-in `compose.s3-storage.yaml` mounts them at `/run/secrets/s3_access_key` and
  `/run/secrets/s3_secret_key` into `api`, `worker`, `worker-gpu`, `filmcraft` and
  `train` only (and flips every backend switch to `s3`). They are the same pair
  everywhere - there is no per-service key in v1, so every one of those services can
  read, write and delete the whole bucket (accepted risk, see [storage.md](storage.md)).
  `postgres` and `migrate` never see them, and `filmcraft-web` mounts no secret at all:
  it stays credential-free and reaches media only through the API proxy.
  `app/config.py` reads the pair from the files through
  `DOSSIER_S3_ACCESS_KEY_FILE` / `DOSSIER_S3_SECRET_KEY_FILE`; the values are never
  environment variables and never logged. The host paths are overridable with
  `S3_ACCESS_KEY_FILE` / `S3_SECRET_KEY_FILE` at interpolation time, like
  `POSTGRES_PASSWORD_FILE`. Both files must exist before `docker compose up`
  *with* `compose.s3-storage.yaml` included.
- SMB/S3 *media-root mount* credentials live in `docker/rclone/rclone.conf`
  (gitignored; see [storage.md](storage.md)). That rclone sidecar pair is unrelated
  to the object-store key above.

The secret path is overridable with `POSTGRES_PASSWORD_FILE=/path/to/file`.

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

Host (publishes Postgres on `127.0.0.1:${POSTGRES_TEST_PORT:-55432}`):

```bash
docker compose -f compose.yaml -f compose.dev.yaml -f compose.test.yaml up -d postgres
$env:DOSSIER_TEST_DATABASE_URL='postgresql+psycopg://dossier:devpassword@127.0.0.1:55432/dossier_test'
uv run pytest -q
```

Container (the default `postgres:5432`, matching `docker compose exec api`):

```bash
docker compose -f compose.yaml -f compose.dev.yaml exec \
  -e DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test \
  api uv run pytest
```

App containers do not receive `DOSSIER_TEST_DATABASE_URL`, and
`tests/conftest.py`'s default only matches the default dev password
(`devpassword`). With a different secret, pass the URL explicitly (derive the
password from the secret; URL-encode it if it contains reserved characters):

```bash
docker compose -f compose.yaml -f compose.dev.yaml exec \
  -e "DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://dossier:$(cat secrets/postgres_password)@postgres:5432/dossier_test" \
  api uv run pytest
```

`test-init.sql` is a Docker entrypoint script: it runs **only when the `pgdata` volume is created**.
On an existing volume create the database once yourself:

```bash
docker compose exec postgres createdb -U dossier dossier_test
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
`/ready` returns 503 with `database`/`valkey` state instead of crashing, while `/health` stays a
pure liveness check.

## Hardening and limits

The `api`, `worker`, `filmcraft` and `train` runtime images run as `dossier` (uid 10001). `/data/*` mount
points exist in the image, so a fresh named volume inherits that ownership. Volumes created
earlier (root-owned) need a one-time fix before switching. `docker compose ... config --images`
lists the real image names (e.g. `dossier-api`, `dossier-worker`; all app images run as 10001).
One line per volume, copy-pasteable in bash or PowerShell:

```bash
docker run --rm --user root -v dossier_datasets:/data/datasets --entrypoint chown dossier-api -R 10001:10001 /data/datasets
docker run --rm --user root -v dossier_uploads:/data/uploads --entrypoint chown dossier-api -R 10001:10001 /data/uploads
docker run --rm --user root -v dossier_models:/data/models --entrypoint chown dossier-api -R 10001:10001 /data/models
docker run --rm --user root -v dossier_exports:/data/exports --entrypoint chown dossier-api -R 10001:10001 /data/exports
docker run --rm --user root -v dossier_runs:/data/runs --entrypoint chown dossier-api -R 10001:10001 /data/runs
docker run --rm --user root -v dossier_resources:/data/resources --entrypoint chown dossier-api -R 10001:10001 /data/resources
docker run --rm --user root -v dossier_workcache:/data/workcache --entrypoint chown dossier-api -R 10001:10001 /data/workcache
```

The dev targets are writable (`compose.dev.yaml` sets `read_only: false`) and run as the same `dossier`
user: they install and run through `uv` with `HOME` and caches under `/tmp`, and tests write into
`/app`. Volumes created by the earlier root-running dev targets stay root-owned, so an upgraded dev
environment must either `docker compose -f compose.yaml -f compose.dev.yaml down -v` or run the chown
lines above once. The runtime services use
`init: true`, `cap_drop: [ALL]`, `no-new-privileges`, and for `api`/`worker`/`filmcraft`/`migrate` a
read-only root filesystem with a `/tmp` tmpfs. `filmcraft-web` is read-only too, with tmpfs on
`/tmp`, `/var/cache/nginx` and `/var/run`; the unprivileged nginx image runs as uid 101 and needs no
capability to listen on 8080. `postgres` keeps its default capabilities because its
entrypoint chowns the data directory; `media-s3`/`media-smb` keep `SYS_ADMIN` for FUSE; `train`
and `worker-gpu` keep a writable filesystem for model/training caches. The FUSE sidecars have no
healthcheck (`rclone mount` has no cheap self-check and a NAS blip would flap them) and do not set
`no-new-privileges`: `fusermount` is a setuid helper and that combination must be verified against
a real FUSE mount first.

Documented limits (CPU services only):

| Service | `mem_limit` | `cpus` |
|---|---|---|
| `api` | 2g | 2 |
| `worker` | 6g | 4 |
| `filmcraft` | 8g | 4 |
| `filmcraft-web` | 256m | 1 |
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
API can still import the task registry. `transcribe` writes `analysis/transcript.json` and
`analysis/captions.srt` for an episode (mono 16 kHz WAV extracted from the same program/audio
source the rough cut uses), and `filmcraft_build` then imports a copy of the SRT
remapped onto the rough cut's gap-compressed output timeline (the stored file
stays in absolute program time). It runs once
(`max_tries=1`, 6 h timeout): a failed run is re-driven by the operator, and a second run either
republishes identical output or fails with a conflict when another run published meanwhile.

The API enqueues through `POST /api/jobs` with `{kind, episode_id?, params}`, returns 202, and is
idempotent per `(episode_id, kind, params)`; the index treats NULL episodes as equal, and snapshot
exports deliberately reset a succeeded job so a changed roster can be re-exported. Only registered
kinds are accepted (unknown kind -> 422); `POST /api/jobs/{id}/cancel` marks the row cancelled and
best-effort aborts the arq job.
`GET /api/jobs` filters by `status`, `kind` and `episode_id`; `/ws/jobs` polls the newest 50 jobs
once per second.

GPU handlers take `lock:gpu:<device>` (`SET ... NX PX 300000`, a 5-minute lease) with a
heartbeat at one third of it (100 s) that extends via Lua compare-and-pexpire; release is a Lua
compare-and-delete in `finally`. A second job on the same device fails fast. `worker-gpu` runs
with `DOSSIER_WORKER_MAX_JOBS=1`, and the `train` profile also reserves `gpu:0`, so never run
`train` and `worker-gpu` together. A failed/cancelled row can be re-enqueued under the same id
after the input is unchanged; `reconcile_jobs` (cpu queue) repairs rows whose arq job vanished.
`gc_resources` and `gc_exports` (also cpu) are maintenance sweeps: a repeated request re-runs them
instead of returning the succeeded row, and both report counts only. See
[storage.md](storage.md#garbage-collection).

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
path and `DOSSIER_FILMCRAFT_DATA_DIR` all live on the `/tmp` tmpfs.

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
- `filmcraft_export` writes `/data/exports/<episode>/<revision>/<name>` plus a `<name>.json`
  sidecar manifest, after probing the file (one H.264 video stream, AAC when the sequence has
  audio, duration within one frame). An existing name is never overwritten (409); the Task 12
  ranged download endpoint serves it.
- `filmcraft_proxy` writes `analysis/edit/proxies/<source_id>.mp4` (H.264 8-bit 4:2:0 + AAC,
  at most 1280 px wide, passthrough frame rate, faststart) with a `.json` sidecar of both
  probes. A proxy only publishes when its streams, rate, duration (one frame) and start time
  (half a frame) match the source; a valid pair is reused, a stale one replaced atomically.

All three are `max_tries=1` with timeouts of 10 min (render), 4 h (export) and 60 min (proxy);
`job.params` keeps `revision`/`name`/`source_ids` so a retry re-runs the exact revision. A
failure or cancellation kills the CLI/ffmpeg tree and leaves no partial output.

The browser editor opens `POST /api/episodes/{id}/edit/session` and receives a short-lived
capability token plus virtual names for the project, the media proxies and the active show
resources. Sessions are process-local (no table): a restart or a newer session invalidates the
old token. If a source proxy is missing or stale, the route enqueues `filmcraft_proxy` and
answers 409 with the job id and `Retry-After` instead of a broken session. Media and resource
bytes are served with `Range`/HEAD support under the same session allowlist and
`Cache-Control: no-store`; the token travels in `X-Dossier-Edit-Token` (or the `token` query
parameter, which the `uvicorn.access` log filter redacts) and is never logged.

### FilmCraft web editor (`filmcraft-web`)

`filmcraft-web` builds `docker/filmcraft-web.Dockerfile`: unprivileged nginx (uid 101, `:8080`,
published on `127.0.0.1:8001`) serving the FilmCraft 0.21.1 web editor at `/editor/` and the
Dossier host page at `/host/`. The web release is the pinned asset

- `https://github.com/storytold/filmcraft/releases/download/v0.21.1/filmcraft-web-0.21.1.zip`
- sha256 `76ac2218397c3a1452dd3b9c7f434be1040820e9d4eff0d6c25f272276200854`

downloaded by BuildKit at build time with `ADD --checksum=sha256:<digest>` and never committed;
the Dockerfile also asserts the 69,985,540-byte wasm. It is a single-threaded build, so the
container deliberately sends **no** COOP/COEP headers. Assets are precompressed at build time and
served with `gzip_static`; hashed js/wasm URLs are immutable, HTML is `no-cache`. The editor is
frameable only by the same origin (`frame-ancestors 'self'`) and the host page not at all
(`frame-ancestors 'none'`).

The only proxied API surface is `^/api/episodes/[^/]+/edit/` and `^/api/shows/[^/]+/resources/`
to `http://api:8000`; a general `/api/` proxy and the Dossier SPA are not reachable through it,
and everything else is a 404. Both proxy locations set `access_log off` because the media URLs
`importUrl` fetches carry the session token in the query string. Range requests and project
uploads stream (`proxy_buffering off`, `proxy_request_buffering off`).

The host page (`docker/filmcraft-web/host/`) requires `?episode=<uuid>`, creates the session,
waits for the same-origin `filmcraft:ready` message, imports every media and resource under its
virtual name, opens `/api/episodes/{id}/edit/project?browser=1&token=…`, and writes each
`filmcraft:save` project payload back with `PUT`, `If-Match: "rev-<base>"` and
`X-Dossier-Edit-Token`. A stale base is a 409 and writes nothing; after a successful save the
session is stale by design, so the page says so and offers Reopen (a reload that starts a fresh
session and a fresh editor) instead of reusing the old token. Non-project saves (exports,
captions, interchange) are browser downloads, not revisions. The token lives in page memory
only, never in the URL, history, storage or DOM.

The Dossier SPA links to it from an episode row with “Open in editor”, which opens
`http://<current-hostname>:8001/host/?episode=<id>` in a new tab. No extra setting is needed.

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

The `datasets`, `models`, `runs` and `exports` volumes are separate backups. Masters are large and are not
inside Postgres; snapshot or sync those volumes with the storage system that owns them.

The `pg_dump`/`pg_restore` procedure above is verified manually. Automated backups (pgBackRest,
restic) are deferred; do not assume a scheduler exists.

HNSW indexes are built after bulk loads when possible. `maintenance_work_mem` and
`max_parallel_maintenance_workers` are operator knobs, not application settings.

## Verification

```bash
uv run python -c "import app.main"
uv run alembic upgrade head
uv run alembic check
uv run python -m app.checks --schema-only
uv run pytest -q
uv run ruff check app tests tools migrations
uv run mypy app
uv run lint-imports
uv run python tools/export_openapi.py --check
cd web && npm run typecheck && npm run build && npm run lint:tokens
cd web && npm run gen:api && npm run check:api
docker compose -f compose.yaml -f compose.dev.yaml config
docker compose -f compose.yaml -f compose.dev.yaml -f compose.test.yaml config
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml config
docker compose -f compose.yaml -f compose.dev.yaml -f compose.s3.yaml config   # S3_REMOTE set
docker compose -f compose.yaml -f compose.dev.yaml -f compose.smb.yaml config  # SMB_REMOTE set
docker compose -f compose.yaml -f compose.dev.yaml build
docker run --rm dossier-api id -u      # must not print 0
docker run --rm dossier-worker id -u   # must not print 0
docker run --rm dossier-filmcraft id -u  # must not print 0
docker run --rm dossier-filmcraft-web id -u  # must print 101 (unprivileged nginx)
```

With the stack up, the editor container is a quick smoke test (no browser needed):

```bash
curl -sI http://127.0.0.1:8001/editor/ | grep -iE 'content-security|content-type|cache-control'
# no cross-origin-opener/embedder policy; frame-ancestors 'self'; text/html; no-cache
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8001/api/shows   # 404: not proxied
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8001/          # 404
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
cd web && npm run gen:api                    # regenerate schema.d.ts
cd web && npm run check:api                  # regenerate into a temp dir and diff
```

`npm_config_offline=true npm run gen:api` also succeeds with no network access.
`tools/export_openapi.py --check-types` runs the same pinned generator against the live schema
rendered from `app.main` (into a temp dir) and diffs the result with the committed
`web/src/api/schema.d.ts`; `npm run check:api` regenerates from the committed
`web/src/api/openapi.json` and diffs that. The two inputs match whenever `--check` passes, but
they are not the same check: `--check-types` also catches a stale `schema.d.ts` after a codegen
change, while `check:api` is the offline one. `--check` (JSON freshness) needs no Node.
