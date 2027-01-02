# Architecture

Dossier is a self-hosted workshop for building a show's **roster**: the people, their voices,
their faces, and the models that recognise them. It ingests multi-camera masters with one
microphone per speaker, detects faces and voices, lets a human confirm the mapping, measures the
result, and fine-tunes models only after the measurement says it is worth it.

The project is a single FastAPI process serving a built React SPA, one or more arq workers, a
Postgres 19 + pgvector database, and Valkey 8. Compose is the only supported runtime.

## Repository shape

```
app/                  FastAPI application, domain layers, workers
alembic/           Alembic environment and revisions (sync, DDL role)
web/                  React 19 SPA, built into the API image
web/icons/            shared SVG icons (git submodule, pinned)
docker/               API, worker and training images
training/             separate PyTorch environment; never imported by app/
tools/                developer tools (OpenAPI export)
tests/                Postgres-backed tests
docs/                 this document, infrastructure and governance
compose.yaml          production-shaped topology
compose.override.yaml local-dev overrides (auto-loaded; writable dev targets)
compose.test.yaml     host tests: publish Postgres and create dossier_test
compose.storage.yaml  bind mutable volumes under DOSSIER_DATA_HOST
```

`datasets/`, `runs/`, `exports/` and `app/ui/` are gitignored. In Compose every data root
lives in the single external S3 bucket; the only volumes are `pgdata`, `valkeydata`,
`uploads` (staging), `workcache` (ephemeral scratch/cache) and `config` (legacy settings/
secret archives plus the OIDC state-cookie key; live settings are in PostgreSQL).

## Layers

```
app/api          HTTP only: routers, Pydantic schemas, dependency wiring
   |
app/services     use cases, transaction boundaries, domain errors
   |
app/repositories SQLAlchemy queries only: no commit, no HTTP, no policy
   |
app/models       ORM mappings only: no I/O, no service imports
   |
app/db/base      Declarative Base, naming convention, mixins
```

Hard rules, enforced by `import-linter` (`.importlinter`):

- A router never touches an `AsyncSession` or `select()`. It calls one service method and returns a
  Pydantic model.
- A service never imports `fastapi` and never calls `select()`. It composes repositories through the
  `UnitOfWork` and raises `DomainError` subclasses.
- A repository never commits and never raises HTTP errors. It returns entities or raises
  `NotFoundError` from `require()`.
- A model imports only `app.db.base`, `app.models.registry` and SQLAlchemy.
- `app/db` is the lowest layer and imports nothing above it.
- `app/detect`, `app/embed` and `app/annotate` implement protocols in `app/core/protocols.py` and
  are selected through a registry. They never import API, services, repositories or models.
- Queue tasks call services; they never call repositories directly.
- Job validation (`app/services/jobs_validation.py`) reads task specs through the
  `TaskCatalog` port (`app/services/task_catalog.py`) and never imports the `app.queue`
  handler graph; `app.composition` owns the queue wiring.
- `app/storage` is infrastructure below the layer graph: it never imports the API or services.
- `app/checks.py` and `alembic/` sit outside the layer graph because they deliberately inspect
  models and schema.

`UnitOfWork` lives in `app/repositories/unit_of_work.py`; cross-cutting checks live in
`app/checks.py`; Alembic lives in top-level `alembic/`.

## Registries

`app/core/registry.py` defines one generic `Registry[K, T]` with `add`, `get`, `try_get`,
`freeze`, `thawed` and `items`, plus a `register()` decorator. Duplicate keys raise at import;
unknown keys raise `UnknownRegistration`; production freezes the registries after startup.

`app/core/plugin_registry.py` adds the frozen `PluginSpec` metadata and duplicate-safe
`PluginCatalog`; `app/composition.py` is the single composition root that derives one spec per
live task/provider entry and constructs providers, VAD backends and task handlers through
`PluginCatalog.create()` (or `create_spec()` for an entry registered after the first-build
snapshot; queue wrappers and the task catalog port resolve through the composed task catalog).
`app/checks.py` derives its startup backend validation from `PROVIDER_FAMILIES` (which includes
the VAD family) rather than a parallel list, and the read-only `GET /api/catalog` route projects
the composed task/provider specs without secrets. The dependency-free
`app/core/task_descriptors.py` owns the declarative analysis-chain stage table
(`ChainStageDescriptor`: key, order, best-effort flag, segment end, gates) and its selector;
`app/services/jobs_validation.py` derives `ANALYSIS_STAGES`/`_ANALYSIS_STAGE_MAP` from it and
`JobsChain._resolve_chain_stages` delegates to the selector, so chain order and gating stay in
one place without changing persisted job keys or params. The SPA's
`web/src/core/jobKinds.generated.ts` is generated from the task catalog by
`tools/export_job_kinds.py` and its freshness is enforced by
`tests/test_catalog_unification.py`; presentation labels/icons stay in `jobKinds.tsx`.

| Registry | Defined in | Key | Value | Consumer |
|---|---|---|---|---|
| `MODEL_REGISTRY` | `app/models/registry.py` | model name | ORM class | checks, seed/export |
| `REPOSITORY_REGISTRY` | `app/repositories/registry.py` | model class | repository class | `UnitOfWork` |
| `TASK_REGISTRY` | `app/queue/registry.py` | job kind | `TaskSpec` | API enqueue, worker settings |
| `FACE_DETECTORS`, `DIARIZERS`, `ASD_BACKENDS` | `app/detect/registry.py` | backend name | implementation | pipeline, tests |
| `VOICE_EMBEDDERS`, `FACE_EMBEDDERS` | `app/embed/registry.py` | backend name | implementation | pipeline, tests |
| `TRANSCRIBERS` | `app/asr/base.py` | ASR backend name | implementation | `transcribe` service, tests |
| `VAD_BACKENDS` | `app/media/vad.py` | VAD backend name | implementation | speech-interval audit/diarize |

Adding a backend or task is one decorated class or function. Settings names for ASR/VAD are
validated against their live registries; their UI option metadata derives from the same
registries. API and worker dispatch never grow `if kind == "..."` chains. An unknown
user-supplied name maps to HTTP 422; the same error while resolving configured settings is a
startup failure.

Storage stays deliberately single-adapter: `S3ObjectStore` is the only `ObjectStore`
implementation and no `STORAGE_BACKENDS`/selector layer is added until a second real backend
is planned (see `docs/storage.md`).

## Database

- SQLAlchemy 2.1 typed ORM (`Mapped` / `mapped_column`), async `AsyncSession` on psycopg 3.
- Primary keys are `uuidv7()` server defaults; timestamps are timezone-aware.
- Closed sets (`status`, `kind`, `origin`) are `text` + `CheckConstraint`, with matching `StrEnum`s
  in `app/core/enums.py`.
- `show.name` and `person.name` are `citext`. Names and aliases have trigram/array indexes.
- Embeddings use `pgvector` (`vector(192)` voice, `vector(512)` face) with HNSW indexes.
- Relationships default to `lazy="raise_on_sql"`; repositories eager-load what they return.
- The session factory uses `expire_on_commit=False` and `autoflush=False`.

Migrations are synchronous Alembic revisions against `Base.metadata`. Model change → new revision →
review → `upgrade head`. Applied revisions are never edited. The extension preamble
(`vector`, `pg_trgm`, `citext`) is the only hand-written SQL in revision `0001`. Revision
`0002_biometric_fk_indexes` adds the missing `episode_id` indexes on `voiceprint` and `faceprint`;
it is autogenerated from the ORM like every other table and index. `app/checks.py` scans
`app/models/*.py`, imports every module, compares the model mappers to `MODEL_REGISTRY` in both
directions, derives vector dimensions from the ORM `Vector` columns, and freezes both registries
after a successful full run.

### Schema ownership (Alembic-only)

Alembic exclusively owns the schema. A DT9 census at head `0023` found zero
`create_all`/`drop_all` call sites in `app/`, `training/`, `alembic/`,
`tools/` and `tests/`: the test suite migrates a real Postgres with
`alembic upgrade head` (`tests/conftest.py`), and the API/worker lifespans
never upgrade anything — production trusts the one-shot Compose `migrate`
service (`uv run alembic upgrade head && uv run python -m app.checks
--schema-only`), after which `api`, `worker`, `worker-gpu` and
`filmcraft` start (`depends_on: service_completed_successfully`). The
`train` profile service likewise never migrates; it reaches the database
only through short-lived psycopg connections in `dossier_training`.
`tests/test_migration_heads.py` guards the single-head invariant.

Model change → new revision → review → `upgrade head`. Applied revisions are
never edited. Every online Alembic run (the `migrate` service, a manual
operator upgrade, the test suite) is serialised by the session advisory lock
in `app/db/migration_lock.py` (key pair `(0, 0x444F5353)`; DT9 census found
no other `pg_advisory*` site in the repo): `alembic/env.py` takes it on a
dedicated pinned connection around the whole run and releases it in
`finally` on success and failure. Offline mode takes no lock because it
never opens a database session. The lock closes the remaining race a
second `migrate` invocation (by hand, or scaled) could otherwise open
against the first; the Compose `depends_on` chain already keeps the app
services out of it.

Recent revisions follow additive-first expand/contract discipline
(0020 seat origin with a fast-default backfill, 0021/0022 new tables and
nullable columns, 0023 a data-only `jsonb_set` backfill). One filed finding
from the DT9 audit of 0019–0023: 0022 creates
`ix_speaker_turn_resolved_person_id` on the live `speaker_turn` table
without `CONCURRENTLY`, so the build blocks writes for its duration
(low severity at current table sizes; shipped revisions are never edited).
Fleet migration-lint adoption for Dossier remains a follow-up decision.

### Connection budget

Every application engine funnels through `app/db/session.py` and passes
all pool knobs explicitly (no SQLAlchemy defaults on the production path):
`pool_size=5`, `max_overflow=10`, `pool_recycle=1800s`,
`pool_timeout=30s`, `pool_pre_ping=True` (settings defaults in
`app/config.py`, forwarded by `compose.yaml`). Worst case per app-engine
process is 5 + 10 = 15 connections; app processes never take the
migration advisory lock (only the `migrate` service, an operator run
or the test suite do, via `alembic/env.py`), whose lock connection
is one of the two transient connections counted below for the
`migrate` service.
`tests/test_db_pools.py` pins these kwargs and the arithmetic.
Postgres `max_connections=200` is set explicitly in `compose.yaml`
(`POSTGRES_INITDB_ARGS`); that applies only to a freshly initialised
`pgdata` volume — an existing volume keeps its previous setting (the
image default of 100 when unset) until `ALTER SYSTEM SET
max_connections = 200` and a `postgres` restart, or a recreate from backup.
There is no per-connection `statement_timeout` knob; `pool_timeout`
bounds checkout waits only.

| Topology | Worst case | Share of 200 |
|---|---|---|
| One app-engine process (api / worker / worker-gpu / filmcraft) | 15 | 8% |
| Default Compose stack (api + worker + worker-gpu + filmcraft) | 60 | 30% |
| Default stack + overlapping migrate transient | 62 | 31% |
| Train profile stack (train replaces worker-gpu) | 49 | 25% |

Transient engines are `NullPool` one-connection checkouts:
`alembic/env.py` (migration + lock connections, overlapping),
`app/checks.py --schema-only` (after the upgrade, sequential within the
`migrate` container), and `dossier_training`'s per-operation psycopg
connections (at most 2 overlapping). The train service is
profile-gated and GPU-exclusive with `worker-gpu`, so the train row
replaces it rather than adding to it. Raising pool sizes or process
counts requires re-running this arithmetic (ceiling ~70% = 140 of 200).

### Retention inventory

Finite retention already exists where data is disposable:
`gc_exports` (`DOSSIER_EXPORTS_RETENTION_DAYS`, default 30) and
`gc_resources` (`DOSSIER_RESOURCES_GC_GRACE_DAYS`, default 7) sweep object
storage through `app/services/gc.py`.

| Table | Growth driver | Retention today | DT9 verdict |
|---|---|---|---|
| `match_event` | operator identity writes only | none; cascades with its episode | Keep: the face-grouping consumer replays every event for an episode to reconstruct auto-assign provenance (`app/services/matches.py`); deleting old rows corrupts that derivation |
| `turn_speaker_evidence` | one row per scored resolution attempt | non-manual rows deleted on re-resolution (`delete_auto_for_episode`) | Bounded by construction |
| `episode_speaker_audit` | recomputed after diarization | unique `(episode_id, person_id)`, updated in place | Bounded by roster × episodes |
| `job` | one row per queued job | none; terminal rows serve job history and reconcile reads | Operational history, not disposable audit |
| `edit_project_revision` | one row per edit save | none | Version history with a live consumer |

No other audit-like table qualifies for a finite sweep: each candidate
either is bounded by construction or has a live consumer of its full
history, so DT9 files this inventory instead of inventing deletions
for operational data (`docs/data-governance.md` states the same policy).

### Restore drill

The operator procedure lives in `docs/infra.md` (`## Backup and restore`):
logical `pg_dump -Fc` before a migration on a non-empty database, restore
with `pg_restore --clean --if-exists` into an empty database, and back up
`pgdata`, the `config` volume (OIDC state-cookie key plus legacy archives)
and the bucket together, consistently, plus `DOSSIER_SETTINGS_KEY` (it
decrypts the secrets stored in `pgdata`). Dumps and
volumes carry the same secrets custody as the database itself
(`docs/data-governance.md`); encryption at rest is the operator's.
A DT9 scratch drill (throwaway Postgres containers only) originally re-proved
the procedure end to end: migrate to head, seed FK-linked rows, `pg_dump -Fc`,
`pg_restore` into a second fresh database, boot the app against it
(lifespan schema checks + `/readyz` + `/health`) and spot-check counts,
FK integrity and row equality. That round trip is now automated by
`tools/backup_restore/run_drill.py` in the visible CI `backup-restore` job,
covering real PostgreSQL, config-directory copy and a real S3-compatible
bucket backup/restore, with failed-state simulation, checksum/secret/schema
verification, restored-API reads, verified cleanup and fail-closed
configuration; unsupported storage paths are listed in `docs/infra.md`.

## Transactions

Services own transaction boundaries. A long analysis method runs in phases: it reads the rows
and resolves the paths it needs in a short unit of work, calls
`UnitOfWork.end_read_transaction()` to release the connection, runs decode/inference/cropping
with no open transaction, then writes its results in a fresh `transaction()`. SQLAlchemy
autobegins a transaction on the first read, so without the boundary a model call would hold a
Postgres connection `idle in transaction` for its whole duration. ORM scalars needed after the
boundary are copied into plain values or dataclasses first (`expire_on_commit=False` keeps loaded
attributes, but lazy loads are never relied on). A phase boundary never runs inside
`transaction()`: a nested savepoint belongs to its caller, and `end_read_transaction()` raises
instead of bypassing it.

`UnitOfWork.__aexit__` rolls back a read-only transaction quietly, but a session that closes
with uncommitted writes and no exception raises `RuntimeError` in every environment: a service
that writes without `transaction()`/`commit()` fails loudly instead of silently discarding the
work in prod. When an exception is already propagating, the UoW rolls back without replacing it.
Cleanup paths that must reset a failed session use `rollback_if_idle()`, which refuses to roll
back through an open `transaction()`/savepoint.

## Queue and jobs

Valkey + arq. Queues are `cpu`, `gpu:0`, `gpu:1`, `train` and `edit` (`DOSSIER_QUEUE_NAMES`); each
worker consumes the one named by `DOSSIER_QUEUE_NAME` (`cpu` for `worker`, `gpu:0` for
`worker-gpu`, `edit` for `filmcraft`). arq 0.28 takes `_queue_name` on `enqueue_job`, not the older `_queue`, so every
enqueue/cancel path passes `_queue_name=spec.queue`; passing the old name would silently become a
task argument.

A job has a Postgres row (`job`) that is the durable source of truth and an arq job id equal to
that row's UUID. `TASK_REGISTRY` decides the queue, timeout and retry count; `WorkerSettings`
derives its arq function list from the registry and wraps each handler so the row transitions
`queued -> running` on the first attempt and `running -> running` on an arq retry (a retry keeps
the original `started_at`). A failed attempt marks the row `failed` only on the final try
(`ctx["job_try"] >= max_tries`); earlier tries leave it `running` so the retry can transition it.
A cancellation never transitions the row: the cancel endpoint already compare-and-set it to
`cancelled` when a user asked, and a worker shutdown leaves it active for a retry or the
reconciler. `succeeded` is only reachable from `running`. A task only reports progress through
`JobService`; it never writes the row or a repository directly.

Enqueue is idempotent: `input_hash = sha256(episode_id + kind + params)`, backed by the partial
unique index `uq_job_input`. A queued/running/succeeded row is returned unchanged; a failed or
cancelled row is reset to `queued` under the same id (clearing `enqueued_at`) and re-enqueued
(`keep_result=0`, so arq deletes the old key). `enqueued_at` records when a queue was last
confirmed to hold the arq job. `enqueue_job` returning `None` is ambiguous (duplicate enqueue or a
deleted finished job), so `JobService.enqueue` probes the arq status: a live (`deferred`, `queued`,
`in_progress`) job returns the row, anything else is a 409 instead of reporting a queued row no
queue holds. `POST /api/jobs/{id}/cancel` marks the row `cancelled` first and then asks arq to abort
with a bounded timeout; only queued/running jobs can be cancelled (otherwise 409). The worker
wrapper's transitions are compare-and-set, so a late completion cannot overwrite `cancelled`.

`JobService.reconcile_jobs` repairs rows whose arq job vanished: a `queued` row older than the
threshold (anchored on `enqueued_at`, or `created_at` when it is NULL) is probed and re-enqueued
when arq no longer holds it (or marked `failed` with a `reconciler:` message when that cannot
succeed); a `running` row whose arq job is `not_found`/`complete` is marked failed. A legacy
row without stored params for a kind with a required parameter
(for example `detect_faces(episode_id)`) is failed with `reconciler: cannot reconstruct parameters
for <kind>: <names>` instead of being enqueued to fail with a `TypeError`. Every change goes
through the same compare-and-set transitions, so it is idempotent and safe to run twice or
concurrently. It is registered as the `reconcile_jobs` task on the `cpu` queue (120 s timeout,
one try); invoke it manually with `POST /api/jobs` and `{"kind": "reconcile_jobs"}`. That kind is a
maintenance action, so the generic route forces a rerun of a succeeded row: repeating the POST
starts a new sweep instead of returning the cached result. Analysis chains add a repair-only pump branch: chain roots (`analyze_episode` rows with `chain_stages` params) are durable rows never enqueued to arq, so the generic branches skip them and the pump completes the one missed enqueue-next step (or fails/cancels the root) from stored stage rows. The root stays `running` while stage rows run, carrying aggregate progress. Live root messages name the current stage (`stage <n>/<total> <kind>`) and carry the hint (re-POST `/analyze` or run `reconcile_jobs`, manual repair), and re-POSTing analyze on an active root pumps a stalled chain immediately (missed next-stage enqueue) without waiting for a sweep. Re-POSTing analyze when the latest root has failed resumes that root in place from its failed fatal stage - same root id, only that stage row re-enqueued, earlier stages untouched; after a succeeded/cancelled root a re-POST starts a new chain. There is no periodic schedule: sweep repair latency is until the next manual `reconcile_jobs` invocation. The same applies to the per-episode
analysis steps (`analyze_episode`, `detect_faces`, `embed_faces`, `diarize_episode`, `embed_voices`,
`transcribe`, `detect_asd`, `backfill_asd_tracks`): their input is the episode's current sources and
turns, so pressing a step again must run it. Kinds keyed on an immutable revision or dataset
(FilmCraft render/export, training) keep the idempotent behaviour.

GPU work wraps its body in `gpu_lock`: `SET lock:gpu:<device> <job-id> NX PX 300000` (a 5-minute
lease) with a heartbeat every 100 s (one third of the lease) that extends it through a Lua
compare-and-pexpire. Release is a Lua compare-and-delete, so an owner whose lease expired can
never delete or extend another job's lock. A second job on the same device fails immediately with
a clear `GpuBusyError`. If the heartbeat loses the lease it logs an error, sets `lock.lost`, and
stops extending; the body is not force cancelled, so a body that can check `lost` should stop at
its next safe point. `worker-gpu` runs with `DOSSIER_WORKER_MAX_JOBS=1`: one GPU, one job. The
`train` profile also reserves `gpu:0`, so the operator rule is to never run `train` and
`worker-gpu` at the same time; the device lock is a backstop, not a scheduler.

`/ws/jobs` polls the job table about once per second and pushes `{"type": "jobs", "items": [...]}`
using the same `JobService` read path; it is read-only and unauthenticated in v1. The FastAPI
lifespan creates the arq pool on `app.state` and closes it on shutdown, so importing the app and
exporting OpenAPI still touch neither Postgres nor Valkey. The worker's `on_startup` runs the same
registry/task checks, freezes the registries and leaves `app.checks.validate_backends()` as the
M3b seam for resolving configured backend names. The import-linter queue contract forbids direct
`app.queue -> app.repositories` imports and allows the intended indirect hop through
`app.services`.

## Readiness

`/health` is liveness only and never touches a dependency (always 200, including during
first-run setup, so container healthchecks never flap). `/readyz` is the setup-aware
readiness probe and every path returns the canonical fleet shape
`{status, checks}` with `Cache-Control: no-store` (200 only when ready,
otherwise 503; DD2 below). Until setup completes it answers 503 degraded
with `checks.setup` = `not_configured` plus the frozen legacy top-level
`setup_complete: false`. After setup, while the live S3 config is
incomplete (a local check, no network), it answers 503 degraded with
`checks.setup` = `ok` and `checks.s3` = `not_configured`, plus the frozen
legacy `setup_complete: true`, `s3_configured: false` and the secret-free
closed-literal `reason: "s3_not_configured"`. With S3 configured it runs
the dependency checks - `SELECT 1` through the async engine and `PING`
through a short-lived `redis.asyncio` client - under one 2s total bound
(`asyncio.wait_for` over the gathered legs): 200 when both answer `ok`,
503 with per-dependency `ok`/`unavailable` state in
`checks.database`/`checks.valkey` otherwise (a leg that finished before
the bound keeps its result; request cancellation propagates into both
legs). Only `/health` and `/readyz` pass the setup gate.
Liveness and readiness must stay
separate: workers wait on the API's `service_healthy`, so a readiness flap during setup
would wedge the stack. Importing `app.main` opens no connections, so the OpenAPI export and
container start do not require a running database.

## Observability

### JSON logs (DT8)

Every long-lived Dossier process emits one JSON object per log line. The
root/app handler and uvicorn's access handler write to stdout; uvicorn's own
error handler keeps the stderr stream uvicorn configures for it. Docker's
json-file driver captures both. The shared fleet field set is:
`timestamp` (RFC 3339 UTC, millisecond precision, `Z` suffix),
`level`, `logger`, `service` (`"dossier"`), `version`
(`app.__version__` for the app processes, `dossier_training.__version__`
for the train worker - each mirrors its own `pyproject.toml`), and
`message`. `request_id` is present only while a request id is bound
(the DT3 `X-Request-ID` contextvar in the API; workers and startup lines
omit it), `exception`/`stack` appear only with traceback/stack info, and
uvicorn access records additionally carry `status_code`; redacted caller
custom fields are included too. The formatter, redaction policy/filter and
request-id primitives come from `quoin-web`; Dossier keeps only its host
policy (lowercase `?token=`, `dos_` tokens, scoped setup-token exemption) and
installation wrappers. Example:

    {"timestamp": "2026-12-15T12:00:00.123Z", "level": "INFO", "logger": "dossier.api", "service": "dossier", "version": "0.1.0", "message": "dossier 0.1.0 starting (env=prod)"}

Editor session tokens stay out of the logs: Dossier's `RedactionFilter`
(legacy alias `TokenRedactionFilter`) rewrites `?token=...` query values on
uvicorn access records (preserving the quoted request line on the
filter/stock `AccessFormatter` path), and the JSON formatter redacts them
again as a second line of defense; that shared second pass collapses a
long token-bearing quoted request line to `[REDACTED]` rather than emitting
the quote. There is no plain-text opt-out: no log-format knob existed before
DT8 and none was added - JSON is always on.

Wiring per long-lived entry point (`install_json_logging()` in
`app/core/logging.py` - idempotent, and re-run per request by
`RequestIdMiddleware`; the train worker uses its own mirror module,
see below):

| Process | Entry point | Wiring |
| --- | --- | --- |
| `api` | `uvicorn app.main:app` (image CMD, `python -m app`) | `app.main` import installs JSON on the root handler it creates plus every handler uvicorn configured before the import; the middleware re-runs the install per request for late handlers |
| `worker`, `worker-gpu`, `filmcraft` (edit queue) | `arq app.queue.settings.WorkerSettings` | Install at `app.queue.settings` import and again in `on_startup` - arq's CLI applies its own plain `dictConfig` after importing the settings module, so only the startup hook can route `arq.*` through JSON; the install makes the `arq` logger non-propagating so its handler is the single output. Arq's own pre-startup lines ("Starting worker for ...") are emitted before `on_startup` runs and may be plain text; everything from startup on is JSON |
| `train` (profile-gated) | `python -m dossier_training.worker` | `worker.main()` and `WorkerSettings.on_startup`. The training package has its own formatter module (`dossier_training/json_logging.py`): the train image contains no `app/` code and training never imports it, so the app formatter cannot be reused there |

One-shot entry points are deliberately not JSON-wired: the `migrate`
service (alembic upgrade + `app.checks --schema-only`), the `tools/*`
CLIs, and the `dossier_training.run` CLI are short-lived commands whose
stdout is their interface. Postgres and Valkey log lines are infra logs,
not app JSON.

### Log rotation

`compose.yaml` defines one shared anchor - `x-logging`: `json-file`
driver, `max-size: "10m"`, `max-file: "3"` - and every service carries
it: `api`, `worker`, `worker-gpu`, `filmcraft`, the profile-gated
`train`, `postgres`, `valkey`, and the one-shot `migrate` service
(bounded rotation is harmless for a one-shot and keeps the rule "every
service, no exceptions" mechanically checkable). The dev/test/storage
overlays define no new services. `tests/test_ci_integrity.py` pins the
anchor and asserts every service in `compose.yaml` carries it, so
dropping rotation from a service - or adding a service without it - fails
the suite. Validate with:

```bash
docker compose -f compose.yaml config >/dev/null
docker compose -f compose.yaml -f compose.override.yaml config >/dev/null
docker compose -f compose.yaml --profile train config >/dev/null
```

### /metrics waiver (DP9) and collectors (D15)

`/metrics` is **not** implemented for Dossier. The plan's condition was
to add a minimal RED + process endpoint only if a Prometheus profile is
adopted; fleet ruling DP9 ships no Prometheus profile, so that condition
is unmet and this is a documented waiver, not an oversight. Revisit
trigger: a Prometheus profile is adopted for the fleet - then add the
minimal route-template-labelled RED metrics plus process metrics
following the fleet pattern (route templates only, never raw paths or
ids). No OTEL collector is deployed either (fleet ruling D15); the JSON
logs above are collector-ready if that ruling changes.

## API errors

Every failing API response uses `ErrorOut` (`app/api/schemas/errors.py`), an
RFC 9457 problem document served as `application/problem+json`
(`application/json` stays accepted by clients):
`{"type": "about:blank", "title": str, "status": int, "detail": str,
"instance"?: str, "code": str, "request_id"?: str, "errors"?: [{field, code,
detail}]}`.

`code` is a stable machine-readable string and `detail` is always a string (a
non-string `HTTPException` detail is JSON-encoded, sorted keys, into that
string). `title` is the HTTP status phrase and `status` matches the response
status. `instance` is the request path when it is known, and `request_id` is
the `X-Request-ID` correlation id when one is bound. On validation and
settings failures `errors` lists one entry per request location with the
validator's (or envelope) code and a flattened location (`title`,
`items.0.name`, or `request` for a non-object body); validation details follow
`quoin-web`'s safe policy (allowlisted static Pydantic messages pass through
credential redaction, while parsing/custom-validator details use the generic
`invalid value`, non-identifier location segments such as map keys and header
aliases like `If-Match` become `<key>`, and extra-forbidden keys `<extra>`);
there is no legacy `fields` map on the wire. The OpenAPI `ErrorOut` schema
types the same members, documents both media types, and routers document only
the statuses a route can really produce with `responses=errors(...)`, so
`schema.d.ts` types every error as `ErrorOut`.

### Producers

| Producer | Body / content-type | HTTP codes | Verdict |
| --- | --- | --- | --- |
| `domain_error_handler` (`app/api/errors.py`) via `problem_payload` | Canonical members + `{code: <DomainError subclass name>}` / `application/problem+json` | The exception's own status (`401/404/409/413/415/416/422/500/501` per `app/core/exceptions.py`) | Conforms |
| `unknown_registration_handler` (`app/api/errors.py`) | Canonical + `{code: "UnknownRegistration"}` | `422` | Conforms |
| `http_exception_handler` (`app/api/errors.py`) | Canonical + `{code: "HTTPError"}`, preserving status and headers | Passthrough (any) | Conforms |
| `validation_error_handler` (`app/api/errors.py`) | Canonical + `{code: "ValidationError", detail: "request validation failed", errors: [{field, code, detail}]}` | `422` | Conforms |
| `internal_error_handler` (`app/api/errors.py`) | Canonical + `{code: "InternalError", detail: "internal server error"}`; traceback logged server-side, never in the body | `500` | Conforms |
| Raised `HTTPException`s (routers in `app/api/setup.py`, `episodes.py`, `edits.py`, `resources.py`, `app/main.py`; plus FastAPI/Starlette routing `404`/`405`, including the disabled docs/OpenAPI URLs) | Enveloped by `http_exception_handler` above | `400/403/404/422/428/503` at the sites; passthrough in general | Conforms |
| `TrustedHostMiddleware` (`app/api/middleware.py`) | Canonical + `{code: "InvalidHost", detail: "untrusted host header"}` / `application/problem+json`, sent as raw ASGI outside the exception handlers | `400` (WebSocket: close `1008`, no body) | Conforms |
| `SetupGateMiddleware` (`app/api/middleware.py`) | Canonical + `{code: "setup_required", detail}` (two fixed details), or `{code: "HTTPError", detail: "Not Found"}` for `/setup/*` after completion | `503`, `404` (WebSocket: close `1013`/`1008`, no body) | Conforms |
| `RequestIdMiddleware` (`app/api/middleware.py`) unhandled-exception fallback | Canonical + `{code: "InternalError", request_id: <bound id>}` / `application/problem+json`; the exception still propagates (the response has started, so no second body is sent) | `500` | Conforms |
| `MediaFileResponse` (`app/api/responses.py`) 416 interception and `_range_not_satisfiable` (store-backed sibling) | Canonical + `{code: "RangeNotSatisfiable", detail: "requested byte range not satisfiable"}` / `application/problem+json`, `Content-Range` preserved/set | `416` | Conforms. Note the domain path to the same condition (`StorageRangeNotSatisfiableError`) answers `416` with `code` = the class name via the domain handler - same shape, different code string by path |
| `_problem_response` (`app/api/setup.py`, for `SetupProblem` from `app/services/setup.py`: setup completion and model download) | Canonical + `{code: <SetupProblem code or "ValidationError"/"HTTPError">, detail[, errors]}`, `errors` omitted when empty | `422`/`503` passthrough | Conforms. The setup problem's own identifier (settings-key state, S3 probe code, download failure) is the canonical `code`; the legacy `error_code` body member is gone |
| OIDC callback/logout error paths (`app/api/auth.py`) | Canonical + `{code: <AuthRouteError code or "auth_unavailable">}` / `application/problem+json` | The route's own status / `503` | Conforms |
| `_settings_error_response` (`app/api/settings.py`) | Canonical + coded settings-store errors; `ValidationError` puts the normalized field map in `errors` | `409/422/503` | Conforms |
| `/health` and `/readyz` (`app/api/health.py`) | Canonical `{status, checks}` (+ frozen legacy superset fields on the setup/S3 paths), `Cache-Control: no-store` | `200`/`503` | Out of the envelope by design (DT2 canonical health contract, separate from `ErrorOut`) |

Two related paths are conforming by construction rather than by a body of their
own: Starlette's bare-text `400` for a malformed `Range` header is unreachable
through the API's file routes because every GET file path drops implausible
ranges first (`drop_implausible_range` in `app/api/responses.py` and its callers;
the HEAD probe never invokes the file response), and malformed multipart bodies
have no Dossier-built error body - whatever parsing raises inside a covered
handler is enveloped above (the web client's `400 ... parsing the body` string
match in `upload.ts` is legacy tolerance, not a current producer). WebSocket
endpoints emit no HTTP error body at all (gate closes and a clean close from
`app/api/websocket.py` are transport-level signals). The known consumers are the
web client's `ApiError` normalization (`web/src/api/errors.ts`, deriving the
canonical members plus the client-side `fields` view from `errors` and
tolerating extra members), the editor session's save-error detail reader
(`body.detail`, else `body.code`), and the upload path (`ApiError` +
`errorMessage`).
### Error-envelope breaking change (legacy members removed)

The error envelope is now canonical-only: `fields` is gone from every problem
body (validation, settings and setup) and from the `ErrorOut` schema, and the
setup `error_code` body member is gone too (the same identifier is the
canonical `code`; the success-body `error_code`/`models_error_code` members
of the S3 probe and setup status are unchanged). Clients that read
`body.fields` or `body.error_code` from an error response break; generated
clients lose the optional `fields` property. Field-level information is not
lost - every entry is in the RFC 9457 `errors` array. The frontend tests
consume the shared `errorEnvelopes` table from
`@jakeperalta7/ui-components/test/errorEnvelopes`; the local
`web/src/test/error-envelopes.contract.json` remains a backend-only
`ErrorOut` validation fixture, and both tables are canonical-only.
The oasdiff gate below will report the removed response property on the PR.

### OpenAPI breaking-change gate (oasdiff)

CI runs upstream oasdiff against the exported OpenAPI document so an
envelope/schema change cannot silently break clients. The backend job's
`OpenAPI breaking changes (oasdiff)` step (after both `export_openapi` freshness
gates, which prove the committed `web/src/api/openapi.json` is the generated
current spec) runs the digest-pinned Docker Hub image
`tufin/oasdiff:v1.45.0@sha256:735f2507...` - the same image the official
`oasdiff/oasdiff-action` Dockerfile is built `FROM`. No sister repo pins oasdiff
(searched the estate at DT6: zero hits), so this is an upstream pin with the
version in the tag and the digest in the reference, following the `gitleaks`
job's digest-pin pattern in the same workflow; Dependabot's `github-actions`
entry does not bump Docker image references in `run:` blocks, so the pin is
bumped deliberately in the same commit as a test update
(`tests/test_ci_integrity.py` pins the image string).

Base-ref resolution (the backend checkout uses `fetch-depth: 0` for this):

- `pull_request`: base = `merge-base(github.event.pull_request.base.sha, HEAD)`,
  spec extracted with `git show <base>:web/src/api/openapi.json`; the step gates
  with `oasdiff breaking --fail-on WARN` (exit 1 at `ERR` or `WARN`).
- `push`: base = `merge-base(github.event.before, HEAD)` (falling back to the
  parent commit when `before` is the all-zeros branch-creation value, and to a
  `::notice::` skip if the base object is unavailable); the step is
  **report-only** - it prints the breaking changes but exits 0.

Report-only on push is deliberate. A push to `main` cannot be gated
retroactively, and Dossier `main` carries a long pre-gate local history (62
commits ahead of `origin/main` at DT6). Verified locally at DT6: the
`origin/main`..HEAD diff reports exactly 31 `ERR` changes, all
`response-optional-property-added` (new optional response properties on
`additionalProperties: false` schemas) from that pre-gate history. Gating that
range would paint the first big-bang push of `main` red with no pull request to
amend; comparing `origin/main` after the push lands would instead be vacuous
(base == HEAD). So the expected first-push result is: the step runs, prints the
31-change baseline report in the log, and the run stays green because the base
for subsequent pushes is the pushed tip - from then on every push compares
incrementally (report-only), and every pull request gates for real against its
merge-base. Nothing is silently skipped: a missing base object emits an
explicit `::notice::`.

## Frontend

React 19 + Vite 8 + Tailwind 4. The shared UI library `@jakeperalta7/ui-components` is a
pinned npm dependency (exact `1.0.3`, public npm registry, no install auth) consumed as
source through the `@ui` alias; its `tooling/` supplies the Vite plugins and its `scripts/`
run the token and contrast checks. The `icons` submodule is also consumed as source: it is
committed as a gitlink, so update it deliberately with `git submodule update --remote
web/icons` and commit the new pointer. The SPA is built to `web/dist` and copied to
`app/ui` in the API image. The API serves it under `/ui/`; there is no separate frontend
server.

`tools/export_openapi.py` writes `web/src/api/openapi.json`; `pnpm run gen:api` turns it into
`web/src/api/schema.d.ts`. The generator lives in its own `web/codegen` workspace, pinned to
`openapi-typescript@7.13.0` with its own TypeScript 5.x, because the web app's TypeScript 7
toolchain is outside the generator's peer range. Install it once with `npm ci` in
`web/codegen` (the lockfile is committed); afterwards `pnpm run gen:api` and
`pnpm run check:api` run offline. `--check` verifies the JSON without Node, and `--check-types` regenerates the
TypeScript file with the same pinned generator and compares it.

The browser editor is served by the API itself, on the same origin and port as the SPA: the
API image embeds the pinned FilmCraft 0.21.1 web build and serves it at `/editor/`, and the
SPA's in-app editor page (`episodes/:id/editor`) frames it. The host logic in
`web/src/features/editor/` keeps the edit-session capability in memory, imports the session's
media and resources into the editor's virtual `/files/` namespace (one namespace for both), and
opens the translated browser project; `filmcraft:save` payloads go back as new revisions with
`If-Match`, and a stale base is a 409 that writes nothing. There is no second container, proxy
or port; `/host/` is only a redirect into the SPA editor route for old bookmarks. See
[infra.md](infra.md#filmcraft-editor-served-by-the-api).

## Container and bind posture

Compose is the only runtime (see [infra.md](infra.md)). DT10 close-out:

- Only `api` publishes a port. Its host bind defaults to LAN-direct
  (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1); `API_BIND_HOST=127.0.0.1`
  selects the loopback hardening profile. Reachability is not
  authentication: per-user auth is the optional OIDC gate, disabled by
  default (DD3), so out of the box the remaining gates are the
  trusted-`Host` allowlist and — during first-run setup — the
  loopback-only wizard gate. Enable OIDC before exposing beyond a
  trusted LAN.
- Every app service (`api`, `worker`, `worker-gpu`, `filmcraft`,
  `train`, one-shot `migrate`) runs a read-only rootfs with
  `cap_drop: [ALL]` + `no-new-privileges` and a size-bounded
  `noexec,nosuid,nodev` `/tmp` tmpfs; writable paths are the `/data`
  volumes and that tmpfs. `postgres`/`valkey` are the documented
  waivers (entrypoint chown/privilege-drop; appendonly data volume).
  Per-service tmpfs sizes and the evidence behind them are tabled in
  infra.md (Hardening / Published bind) and pinned statically by
  `tests/test_ci_integrity.py`.

## Decision records

### DD1 - LAN-direct published bind (2026-12-15)

- **Context.** The onboarding plan proposed keeping the loopback-default
  bind (`${API_BIND_HOST:-127.0.0.1}:8000`) with a documented LAN
  override. The user ruled the opposite at the DT10 gate: follow the
  estate LAN-direct ruling (D1) for Dossier too.
- **Decision.** `api` is the only published port and defaults to
  `${API_BIND_HOST:-0.0.0.0}:8000` in `compose.yaml` and
  `compose.override.yaml` (DT10 landed the flip; the in-container uvicorn
  bind and the Compose healthcheck are unchanged).
  `API_BIND_HOST=127.0.0.1` remains the documented loopback hardening
  profile.
- **Consequences.** Any LAN/VPN device that can reach the host can
  reach the app; per-user authentication is the optional, default-off OIDC
  gate (DD3), so the remaining default gates are the loopback-only
  setup-token wizard, the trusted-`Host` allowlist and per-session editor
  capability tokens. Treat the LAN as the trust boundary: do not
  port-forward this bind.
  Full warning and override procedure: `docs/infra.md` (Published bind
  (DD1)).
- **Date.** 2026-12-15 (user ruling superseding the loopback proposal;
  landed in DT10, commits `7cf8d5d` + `65124a6`).

### DD2 - `/readyz` additive-superset shape (2026-12-15)

- **Context.** DT1 found the pre-setup and S3-not-configured bodies
  (`{setup_complete...}` / `{s3_configured, reason}`) were not the fleet
  canonical `{status, checks}` shape, while existing consumers (the web
  client's `isReadyBody`/`readyz()` and pinned tests) depended on the
  legacy fields.
- **Decision.** Every `/readyz` path returns canonical `{status, checks}`
  with `Cache-Control: no-store` and HTTP 200 only when ready (503
  otherwise); setup and S3 state are legs inside `checks`
  (`checks.setup`, `checks.s3`), and the legacy top-level fields
  (`setup_complete`; `s3_configured` + `reason`) stay as a frozen
  superset on those paths (see Readiness above). `/health` is untouched.
- **Consequences.** Legacy consumers keep reading the same fields; new
  consumers read one shape everywhere. Removing the frozen fields is a
  future breaking change needing its own consumer census and an
  estate-wide flip, not a cleanup. Landed in DT2 (`3c85208`).
- **Date.** 2026-12-15 (ruled during DT2).

### DD3 - Optional OIDC auth gate, default off (2026-12-16)

- **Context.** DD1 makes the LAN/VPN reachability boundary the default
  posture, with no per-user authentication. Exposing Dossier beyond a
  trusted LAN needs an authentication gate without changing the default
  LAN workflow or letting a misconfigured settings value lock the instance.
- **Decision.** Add an optional provider-agnostic OIDC authorization-code +
  PKCE (S256) gate. Its runtime fields (`oidc_enabled` default `false`,
  issuer URL, client id, write-only client secret, redirect URI, allowed
  groups, `cookie_secure`) are UI-owned and stored in PostgreSQL (the
  client secret encrypted; amended 2026-12-16 by the settings-unification
  standard/ADR 0009). The settings API rejects enabling OIDC without a
  non-blank issuer URL, client id and redirect URI, because the gate fails
  closed on every protected route (including the settings API) when
  incomplete. Disabled auth is a complete middleware bypass (no cookies,
  headers or route changes), preserving DD1. Enabled, `AuthGateMiddleware` sits
  after `SetupGateMiddleware`: `/health`, `/readyz`, the auth
  session/login/callback routes, `/api/setup/*` and non-API static/SPA
  paths stay public; other `/api/*` routes require a valid
  `dossier_session` cookie (401 `auth_required`) and mutating
  `POST`/`PUT`/`PATCH`/`DELETE` requests require a matching
  `X-CSRF-Token` (403 `csrf_invalid`); `/ws/*` closes missing/invalid
  sessions with 1008 before accept. Discovery must echo the configured
  issuer and advertise required endpoints; PKCE always S256; id_tokens
  are verified against the issuer JWKS with an RS256/RS384/RS512
  allowlist and iss/aud/azp/exp/nbf/iat/sub/nonce checks. Allowed groups
  are evaluated from the validated id_token only (before and independent
  of userinfo); userinfo is merged fail-closed when advertised and never
  overrides id_token claims or supplies groups. Cookies are HttpOnly,
  SameSite=Lax, Path=/ (session max-age 7 d; 5-minute signed
  `dossier_oidc_state`); `Secure` is true always when configured, else
  only for https requests. Sessions persist in `auth_sessions` (sha256
  token hash only, CSRF token, idle 12 h, absolute max 7 d, touch
  throttle 60 s); users auto-provision into `auth_users` keyed by unique
  immutable `(issuer, subject)` with profile email/name/preferred_username
  refreshed per login; migration `0024` adds both tables. The state-cookie
  HMAC key is a random 32-byte file `<config_dir>/oidc_state.key`
  (atomic create, mode 0600) on the config volume. Enabled but incomplete
  config (a legacy import or direct store write; the settings API rejects
  it) fails closed: protected
  API routes answer 503 `auth_misconfigured` (WebSockets close 1008 before
  accept), the session probe reports
  `auth_enabled: true, authenticated: false`, login answers 503, and the
  startup warning names missing setting names only. Endpoints:
  `GET /api/auth/session`, `GET /api/auth/oidc/login?next=`,
  `GET /api/auth/oidc/callback`, `POST /api/auth/logout` (204), with the
  canonical `ErrorOut` error envelope (see API errors above).
- **Consequences.** Default LAN behavior and the DD1 bind are unchanged;
  enabling OIDC is the documented hardening path before untrusted
  exposure. Any admitted user has full application access (no roles in
  phase 1), there are no local passwords, logout is local-only (the
  provider session is untouched), and the state key belongs in the config
  volume backup (losing it only invalidates in-flight state cookies).
  The gate does not replace TLS or network controls; see
  `docs/infra.md` (Authentication (optional OIDC)).
- **Date.** 2026-12-16.

### DD4 - Scoped API tokens and the public /api/v1 contract (2026-12-20)

- **Context.** Dossier's API is unversioned `/api` with optional OIDC
  sessions, no roles and no programmatic credentials. Scripts, the future
  Python client and the future MCP server need a scoped, revocable,
  expiring credential and a stable public contract. The ecosystem program
  contract is hub ADR 0022 (`0022-api-token-client-mcp-program.md` in the
  ecosystem hub), which sets the shared token format, scope, expiry, CSRF,
  forbidden-path and packaging canon; this record is Dossier's local
  decision.
- **Decision.** Add hashed `dos_` API tokens (`auth_tokens`, migration
  `0026`) owned by `auth_users`, and the additive public programmatic
  surface `/api/v1`. Existing UI/session routes under `/api` are
  unchanged. Concretely:
  - **Format/storage.** `dos_` + 32 urlsafe bytes (256 bits); only the
    SHA-256 hex digest is stored (unique index). The plaintext is returned
    once by the create endpoint and never again, never logged and never
    in error details. Deleting a user cascades to their tokens.
  - **Scopes.** `read`/`write` only, default `read`, `write` implies
    `read`. Safe methods need `read` or `write`; unsafe methods need
    `write`. Server-side enforcement is the authorization boundary.
  - **Expiry/revocation.** `expires_at` is required (90-day default,
    365-day maximum, no never-expires option). Expired and revoked tokens
    are rejected on every request; revocation is immediate (one DB lookup
    per request). Rotation is create-new-then-revoke-old; no in-place
    rotate endpoint in v1.
  - **Precedence/CSRF.** Only `Authorization: Bearer` is accepted (never
    a query parameter or cookie). A present invalid/expired/revoked bearer
    answers the uniform 401 `auth_required` and never falls back to the
    session cookie. CSRF is waived only after the bearer validated in the
    database, and never on login/logout/OIDC/setup paths.
  - **Forbidden families.** A validated token gets 403 `scope_forbidden`
    on `/api/settings` (it can disable OIDC or change the issuer),
    `/api/setup`, `/setup`, `/api/auth/tokens`, `/api/auth/oidc`,
    `/api/auth/logout` (plus their `/api/v1` equivalents), on every
    `/api/episodes/{episode_id}/edit...` editor capability route (those
    mint or consume a capability that bypasses normal scopes), and on
    every other legacy `/api/auth` path except the exact
    `/api/auth/session` probe (fail-closed for future auth routes).
    Read-only tokens get 403 `insufficient_scope` on unsafe methods.
  - **Management.** `POST/GET /api/auth/tokens` and
    `DELETE /api/auth/tokens/{token_id}` are session-only (the gate and
    the route dependency both refuse token callers) and CSRF-protected;
    each user sees only their own tokens. The list uses the ADR 0014
    `Page` envelope (`items`, `total`, `limit`, `offset`; default 50,
    max 200). The Settings UI creates (one-time reveal), lists and
    revokes them; it shows an explanatory notice while OIDC is disabled.
  - **Auth-disabled behavior.** DD1 is preserved exactly: when OIDC is
    disabled the gate ignores any bearer header (pass-through) and the
    token routes answer 404 `oidc_not_configured`. The WebSocket
    `/ws/jobs` stays session-cookie-only (no token tickets in v1);
    programmatic clients poll `GET /api/jobs`.
  - **Public contract.** `/api/v1` re-exposes an explicit allowlist of
    JSON business operations (settings/setup/auth/OIDC/token management,
    editor capability sessions, multipart uploads, binary media/downloads,
    text exports and the WebSocket are excluded), each with a stable
    explicit operation id. `contracts/openapi-v1.json` is the
    committed public contract with `bearerAuth` (and `cookieAuth`)
    security schemes; `tools/export_public_api.py --check` enforces
    freshness and `tools/export_openapi.py` keeps the full UI snapshot
    fresh.
  - **Session probe.** `GET /api/auth/session` reports a bearer caller as
    authenticated with its user and a null CSRF token (tokens never carry
    one); cookie sessions, disabled auth and unauthenticated probes keep the
    exact pre-token response shape (no new response fields).
  - **Redaction.** Log redaction covers `dos_` token shapes in addition to
    `Bearer` headers and token query values; create/revoke audit lines carry
    only ids, name, user id and scopes.
- **Consequences.** A read token can read every show's data (including
  media and biometric metadata) because Dossier still has no per-user data
  isolation; tokens never replace TLS or network controls under DD1.
  Token hashes travel in Postgres backups (plaintext never does), and
  losing a token means minting a new one. The public contract is JSON-only
  and additive, so the SPA and existing consumers are unaffected;
  `/api/v1` becomes the versioned surface new external consumers target
  (ADR 0008 path-major). Per-user roles, OAuth delegation, token auth on
  WebSockets and fine-grained scopes remain out of v1.
- **Date.** 2026-12-20.

## Current state

M0 through M8 are implemented. M0 installed the scaffold, security headers, DB base/mixins,
the generic registry, Compose topology and the SPA shell. M1 added `app/db/session.py`,
`app/repositories/unit_of_work.py`, the 14 ORM models and repositories, `app/checks.py`, and
revision `0001_initial`; `0002` indexes the biometric foreign keys, `0003` makes the job input
index null-safe so show-scoped jobs are also idempotent, and `0004` adds per-stream sources.

M2 added bundle discovery, probing, hashing, `IngestService`, range media playback and the
show/episode pages. M3 made the queue real (arq, Postgres job rows, `/api/jobs`, `/ws/jobs`,
per-device GPU locks), added the YuNet/sherpa/ERes2Net/Light-ASD backends, face tracks,
diarization, voiceprints, thumbnails and the episode timeline. M4 added the mapping page,
confirmation, enrollment and confirmed-only RTTM/JSON exports. M5 added the evaluation metrics,
training-run API and train-profile worker; M6 vendorizes Light-ASD and exports a TorchScript/ONNX
ASD artifact; M7 vendorizes the 3D-Speaker ERes2Net recipe, exports a feature-input ONNX model and
calibrates `match_floor`/`match_margin`. M8 writes the Dossier-owned roster export bundle (manifest, neutral roster mapping, thresholds and weights).

Local ASR is post-M8 too: the `transcribe` task (gpu queue when
`DOSSIER_ASR_DEVICE` requests CUDA on faster-whisper, else cpu queue) resolves the episode's program
angle and audio source through the same selection helpers as the rough-cut build, extracts a
mono 16 kHz WAV, transcribes it with a local model, labels segments from diarization turns by
overlap and atomically publishes the transcript and the SRT the build's caption import reads.

Post-M8 ingest is UI-first: multiple video files are angles, and named audio streams in a
multi-track container become one `source` per speaker with a `stream_index`. Creating an episode
automatically enqueues `analyze_episode` (faces, turns, voiceprints); the review page lets a human
create people, assign faces and confirm mappings. Episodes are created only by
uploading files, whose masters are PUT into the bucket at ingest. Speaker audio
is published to the bucket workspace with a local
validated working copy for VAD, voiceprints and playback. `episode.toml` is an optional import
format rather than the normal path.

The `lifespan` in `app/main.py` freezes the model, repository, task and backend registries,
validates configured backend names in every env, runs the full `app.checks.run()` in dev, opens
the arq pool and closes it plus the engine on shutdown. The worker performs the same validation in
`on_startup`, freezes every registry, and disposes the engine in `on_shutdown`.

Object storage (Phases 1-5) lives in `app/storage/`: one async
`ObjectStore` protocol (`head`, streaming/range reads, SHA-256-hashing
writes, conditional PUT, paginated listing, multipart listing/abort,
delete, server-side copy) with a boto3 S3 adapter — S3 is the only
backend; there are no per-root backend switches. Every data root
(resources, datasets, exports, models, runs) uses the one bucket,
key layouts mirror today's relative paths under a per-root prefix, and
publish contracts are marker/generation based (sidecar PUT last, DB row
or pointer flip as the commit). The Tier 2 working-set cache
(`app/storage/cache.py`) materializes managed masters for subprocess
consumers with pin leases; the models download cache
(`app/storage/models.py`) reuses the same mechanics under `models_dir`;
GC (`app/services/gc.py`) is listing-based and fail-closed.
Storage owns the object-key vocabulary it needs (`app/storage/keys.py`,
re-exported by `app/services/paths.py` for existing importers), so it
stays independent of the application layers above it.
The train profile never imports `app/`: `training/dossier_training/
storage.py` is its own minimal sync client for dataset materialization
and run/model uploads.

Operator configuration is not an env file: there is none, and the app never reads one.
Bootstrap configuration (database DSN/password file, Valkey URL, encryption key, pool and
process wiring) arrives as a strict allowlist of environment variables (host shell / Compose
interpolation into `x-app-env`, with `app/config.py` defaults). Every other runtime setting
(S3, OIDC, thresholds, backends, paths, limits, retention, queue tuning, cookie security,
trusted hosts) is UI-owned and stored in PostgreSQL (`settings_values`,
`settings_secrets` encrypted, `settings_state` with a monotonic revision); legacy
`DOSSIER_*` env vars and `settings.json`/secret files are imported once when the store lacks
a value and are ignored afterwards. The standalone `/setup` wizard collects the S3 bucket
settings and downloads the model artifacts: with no completion marker the API boots into
setup mode — `/health` 200, `/readyz` 503 degraded (canonical `checks.setup` =
`not_configured`, legacy `setup_complete: false` frozen), every other API route 503
`setup_required` and the SPA redirects to `/setup` — and the wizard (loopback `Host` +
per-boot one-time token logged as `setup_token=` in the API logs) probes the bucket
settings. Post-setup runtime settings are edited at `/settings`; the settings API also
publishes registry-owned group anchors, advanced flags, mode conditions and code defaults,
and the page renders groups as disclosures with page-scoped save/discard and draft
(keep/replace/clear) secrets. See
[storage.md](storage.md#runtime-settings-in-postgresql) and
[infra.md](infra.md#configuration).

## Deferred decisions

Per-user authorization (roles, per-show access) is deferred: the optional
OIDC gate (DD3) authenticates users only and grants every provisioned user
full application access; there are no local password accounts and no
provider logout propagation. With OIDC disabled (the default), LAN/VPN
reachability remains the trust boundary under DD1 — enable OIDC and TLS
before exposing the API beyond a trusted LAN. Single GPU (`gpu:0`) for v1.
Face identity defaults to the bundled Apache-2.0 SFace backend; ArcFace is optional and
non-commercial. Seats plus manual mapping remain the v1 path.
Speech recognition is local (faster-whisper default, sherpa-onnx fallback) and writes
`analysis/transcript.json` + `analysis/captions.srt`; importing an external transcript remains
the way to bring in an existing one. Content-addressed storage is not in v1; dedupe uses the
partial unique `(show_id, source_hash)` index.
