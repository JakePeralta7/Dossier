# Storage and external media

Dossier keeps two things separate:

- **Media** — the original angles and speaker tracks.
- **Workspace** — `episode.toml`, `analysis/`, thumbnails, labels and the speaker
  audio cache.

A *managed* episode PUTs its media into the bucket under the workspace prefix
`datasets/<episode.workspace>/angles|audio/<file>`. A *reference* episode
(legacy, not yet converted) still has its masters only on a configured
read-only **media root**: the app no longer reads them in place — playback
and job paths fail visibly on the missing bucket object until the masters
are imported into the bucket (see "Importing reference masters" below; the
importer and re-ingest are the two paths that still read the root), after
which the episode is managed and the root is only its import
source/archive. Episodes created from a media root in the current code are
imported the same way at creation. Media roots are import-only: nothing
ever writes to them.

## Media roots

A media root is a directory already mounted into the API and worker containers:

```toml
# DOSSIER_MEDIA_ROOTS (JSON)
[
  {"name": "podcasts", "kind": "smb", "path": "/media/podcasts"},
  {"name": "archive", "kind": "s3", "path": "/media/s3"}
]
```

Use the persisted `media_roots_file` setting (or its `DOSSIER_MEDIA_ROOTS_FILE`
env override, e.g. `/run/config/media-roots.json`) for a file instead.
Names are lowercase letters, digits, `-` and `_`. Paths must be absolute inside
the container. Never put credentials in this file.

The UI lists roots from `GET /api/storage/roots`, browses them through
`GET /api/storage/roots/{name}/browse`, and creates a reference episode by
posting `storage_root` and a root-relative `source_path`.

In the New episode dialog: choose the root, open the episode folder, then press
**Ingest episode**. Dossier creates the local workspace, detects angles and
speaker tracks, and starts `analyze_episode`. When the job finishes, **Review
lineup** shows one row per speaker; create people, assign faces, merge splits and
confirm. Re-ingesting a ready reference episode is allowed: it re-reads the
bundle on the mount and PUTs the masters into the bucket from the root (so
changed files on the mount are picked up at that moment), registering the
episode managed; the root is then only the import source it came from, and
later changes on the mount are not seen until another import/re-ingest.

## Importing reference masters into the bucket

Media roots are **import-only** in object-store mode: they are where masters
arrive from (SMB/S3 archive), never where Dossier reads them from once
converted, and never written to. Existing reference episodes convert with:

```bash
uv run python tools/import_reference_masters.py --check-config
uv run python tools/import_reference_masters.py --dry-run
uv run python tools/import_reference_masters.py [--episode-id <uuid>]
```

Per distinct master file the tool stream-copies from the media root to the
managed key `datasets/<episode.workspace>/angles|audio/<file>` (the layout a
managed ingest writes), verifies the HEAD size and the SHA-256 - against the
row digest when one exists, against the hashed bytes otherwise, recording the
computed digest on non-stream rows - and only then flips the row(s) to
managed in one episode-locked transaction; the episode flips to `managed`
(and forgets its media root) when its last source converts. Re-runs are
idempotent: an object that already verifies is skipped and only flipped. A
missing file, a digest/size mismatch, or an existing bucket object with
different content fails that file closed and leaves its rows untouched -
fix the cause and re-run. `--dry-run` writes nothing and flips nothing.
Exit codes: 0 clean, 1 a file failed, 2 missing
configuration (endpoint/bucket/credential files/database URL, by variable
name only). Because converted masters live under the episode workspace
prefix, deleting the episode makes them GC-eligible under the datasets
orphan sweep like any managed master's. Every reference row must be
converted before cutover completes: until a row converts, its masters exist
only on the media root, so playback and job paths resolve the (missing)
bucket master and fail visibly — nothing is read in place from the root and
nothing is pinned into the working-set cache for it. Conversion (creation,
re-ingest, or this tool) is the only way back.

## Keeping Docker off C:

`compose.storage.yaml` binds the mutable volumes under `DOSSIER_DATA_HOST`
(default `D:/Dossier`):

```bash
DOSSIER_DATA_HOST=D:/Dossier \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml up -d --build
```

It moves Postgres, Valkey, uploads and the derived workcache under
`DOSSIER_DATA_HOST`. The `config` volume (persisted settings plus the
wizard-written S3 key files) also still exists but this overlay does not move
it; every data root is in the bucket. Create the directories first if your Docker version does not. This is
the quickest fix when the Docker WSL disk is filling C:.

## Uploads

Browser uploads are staged under `upload_dir` before ingest. One request is
bounded by `DOSSIER_UPLOAD_MAX_FILES` (default 100) and
`DOSSIER_UPLOAD_MAX_BYTES` (default 16 GiB). Relative names are validated
against the rules Windows and SMB enforce — reserved device names (`CON`,
`PRN`, `NUL`, `COM1`…, even with an extension), trailing dots or spaces,
control characters, `<>"|?*`, and components over 255 characters — and are
compared case-insensitively, so `A.mp4` and `a.mp4` cannot overwrite each other.
A failed upload removes the whole staging tree.

## Show resources

Each show owns a catalog of reusable assets: fonts, end cards, brand images and
SFX. There are **no bundled defaults**; the catalog starts empty and the UI
offers an upload action instead of a preset list. Rows live in `show_resource`
and blobs live in the bucket at their content-addressed keys; local staging
uses ephemeral scratch only, never under the datasets or models roots.

The blob is content-addressed as
`<show_id>/<kind>/<sha256>/<sanitized filename>`; the row keeps the POSIX
relative path, the hash and the display filename. Uploads are staged under a
`.staging/<uuid>/` scratch tree, copied in bounded chunks while hashing (the
per-file cap is enforced during the copy), validated, then promoted. Identical
bytes in the same show and kind reuse one blob and discard the staging copy.

Promotion goes through the `app/storage/` object-store adapter (S3 is the
only backend; there are no per-root backend switches):

- The staged file is PUT (multipart above 64 MiB) to its content-addressed
  key; HEAD-ing the canonical filename, then listing the SHA prefix,
  replicates the existing-file-wins reuse rule. Staging and validation stay
  on local scratch because ffprobe/fontTools need a seekable file.
  Thumbnails are published to the `.thumbs/<sha256>.jpg` key (decoded from a
  temporary local download by the same bounded ffmpeg run), and
  file/thumbnail reads stream through the API with the unchanged
  `ETag: "<sha256>"`, 304 and single-range / JSON-416 contract - there are
  no presigned URLs. See "Object store (Phase 1)" below.

Accepted content is validated from the file itself, not from the browser's
`Content-Type`:

| Kind | Extensions | Content check |
|---|---|---|
| `font` | `.ttf`, `.otf`, `.ttc` | parsed with fontTools (first face for a collection); stores family, subfamily and version |
| `end_card` | `.png`, `.jpg`, `.jpeg`, `.webp`, `.mp4`, `.mov`, `.webm` | ffprobe: a decodable image or a video stream |
| `brand` | `.png`, `.jpg`, `.jpeg`, `.webp` | ffprobe: a decodable image |
| `sfx` | `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aif`, `.aiff`, `.opus` | ffprobe: an audio stream |

SVG is rejected. Caps are `DOSSIER_RESOURCES_MAX_BYTES` (default 512 MiB per
file, 413 when exceeded) and `DOSSIER_RESOURCES_MAX_PER_SHOW` (default 200
active rows, 409 when exceeded). Archiving keeps the row and its blob;
replacing a file archives the old row and inserts a new one with the same name,
so old revisions still resolve.

### Garbage collection

Two CPU maintenance jobs bound disk growth. Both are ordinary registered kinds
(`POST /api/jobs` with `{"kind": "gc_resources"}` or `{"kind": "gc_exports"}`),
report counts only, never a host path, and are safe to re-run:

- `gc_resources` keeps every blob referenced by an active **or archived**
  `show_resource` row and every sha256 recorded in a stored edit-revision
  manifest (a manifest has no show, so a hash keeps the blob under every
  show). It deletes only unreferenced regular files older than
  `DOSSIER_RESOURCES_GC_GRACE_DAYS` (default 7; `0` means "sweep immediately",
  not "keep", so keep a non-zero grace while uploads may be in flight - an
  upload promoted just before the sweep and not yet committed can race it),
  removes unreferenced `.thumbs/` previews, sweeps stale upload staging under
  `.staging/` and prunes empty directories. Symlinks and paths escaping the
  root are never touched. A workspace that is missing or unlistable, a
  symlinked manifests directory or a manifest that cannot be read blocks
  deletion for that run (a warning is reported) instead of guessing. The
  sweep is listing-based with the same fail-closed contract - see "Object
  store (Phase 5)" below.
- `gc_exports` removes published export units (the media and its mandatory
  `.json` sidecar, both or neither) older than `DOSSIER_EXPORTS_RETENTION_DAYS`
  (default 30; `0` keeps every export) and stale temporary files (`.tmp-*`,
  `.staging*`, `.<name>.tmp-<uuid>`) older than a day under the exports,
  revisions and proxies roots. Canonical revisions and proxies are never
  touched.

Both kinds are in the "rerun succeeded kinds" set: a repeated request runs the
sweep again instead of returning the cached succeeded row.

There is no `resources` volume: blobs and previews live in the bucket, and
local staging (upload staging, `.staging` scratch for thumbnail decoding)
uses the ephemeral workcache scratch (`/data`) the app services mount. Editor
sessions bind the canonical resources path for translation while streaming
bucket blobs through the session resource route (Phase 3).

## SMB

`compose.smb.yaml` runs one `rclone mount` sidecar and shares `/media/podcasts`
with the API and workers. SMB credentials live in
`docker/rclone/rclone.conf` (gitignored), never in the Compose file: Docker
volume options only accept inline `o=username=,password=` values, which would be
visible in `docker inspect`.

```bash
# docker/rclone/rclone.conf (gitignored)
# [smb]
# type = smb
# host = truenas.elad.net
# user = dossier-ro
# pass = ...            # rclone obscure <password>

SMB_REMOTE=smb:Media/Podcasts \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.smb.yaml up -d
```

Set `DOSSIER_RCLONE_SMB_CACHE` to a directory on `D:`. The VFS cache is bounded
by `RCLONE_CACHE_SIZE` (default `50G`). The sidecar needs `/dev/fuse` and
`SYS_ADMIN`; that is already in the override. The API and workers mount the
shared volume read-only with `rslave` propagation: they see the FUSE mount the
sidecar creates after they start, but cannot write to it.

The container path is `/media/podcasts`; a bundle below the share is selected in
the UI as `Pottercast/S7/E10`.

The rclone mount uses a fresh `podcasts-media` volume. The old CIFS-backed
`podcasts` volume still carries the SMB credentials in its driver options, so
remove it after recreating the stack (nothing may reference it):

```bash
docker volume rm dossier_podcasts
```

Directly bind-mounting a Windows mapped drive (`-v Z:\...`) does **not** work in
Docker Desktop Linux containers; the container sees an empty directory.

## S3

`compose.s3.yaml` runs one `rclone mount` sidecar and shares `/media/s3` with the
API and workers:

```bash
# docker/rclone/rclone.conf (gitignored)
# [s3]
# type = s3
# provider = Other
# access_key_id = ...
# secret_access_key = ...
# endpoint = https://truenas.elad.net:9000

S3_REMOTE=s3:podcast-media \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.s3.yaml up -d
```

Set `DOSSIER_RCLONE_CACHE` to a directory on `D:`. The VFS cache is bounded by
`RCLONE_CACHE_SIZE` (default `50G`). The sidecar needs `/dev/fuse` and
`SYS_ADMIN`; that is already in the override.

## Persisted operator settings (`settings.json`)

Operator S3/media-root settings persist in `<config_dir>/settings.json`
(`DOSSIER_CONFIG_DIR`, default `/config` - the `config` compose volume:
read-write in `api`, read-only in `worker`/`worker-gpu`/`filmcraft`/`train`)
instead of an env file, which the app does not read at all. Precedence
everywhere is **env > persisted file > code defaults** (init kwargs beat env
in tests). The first-run setup wizard (Phase 3b) is the writer; the reader
contract it implements against is:

```json
{
  "schema_version": 1,
  "setup_completed_at": "2026-12-10T12:00:00Z",
  "s3_endpoint_url": "https://<endpoint>:9000",
  "s3_bucket": "<bucket>",
  "s3_region": "us-east-1",
  "s3_addressing_style": "path",
  "s3_access_key_file": "/config/secrets/s3_access_key",
  "s3_secret_key_file": "/config/secrets/s3_secret_key",
  "media_roots": "[{\"name\": \"podcasts\", \"kind\": \"smb\", \"path\": \"/media/podcasts\"}]",
  "media_roots_file": "/media-roots.json"
}
```

Only the eight operator keys above may carry into settings - bootstrap
fields (database/queue/`*_dir` paths, backend switches) in the file are
ignored, so the file can never redirect the database or code paths.
`media_roots` accepts the env JSON string form or a JSON array.
`s3_addressing_style` is `path` (default) | `virtual` | `auto` and is wired
into the boto3 client (`auto` omits the knob, letting botocore decide).

Failure and setup semantics:

- **Missing file** = pre-setup defaults; the app imports and boots into setup
  mode. `Settings.setup_complete` is true only when a current-schema file
  carries a non-empty `setup_completed_at`; S3 completeness is the live
  resolver's verdict (`app.storage.resolve_s3_config(...).configured`:
  endpoint + bucket + both key files named). Absent/incomplete S3 config
  never raises at import (including
  `tools/export_openapi.py`); the storage factories fail closed at use
  time instead. An *explicitly set but unreadable/empty* key file is broken
  config and still raises at settings construction.
- **Malformed file** (bad JSON, non-object, missing/wrong
  `schema_version`) fails closed with a `ValueError` naming the file -
  corrupt is never treated as absent.
- **Live pickup:** factories re-resolve S3 config through an mtime-checked
  provider on every construction (`app.storage.resolve_s3_config`), so a
  wizard write is picked up without restart; env vars still win, explicit
  init kwargs on a `Settings` instance still win over both. Bootstrap
  singletons are not re-resolved. The training worker has its own reader of
  the same file/format (`training/dossier_training/storage.py`), and
  `tools/spike_s3.py` falls back to it under env vars when run against the
  real environment.
- `app.config.write_persisted_settings()` is the shared atomic
  (tmp-write/fsync/rename) writer restricted to the operator keys.

### First-run setup wizard (Phase 3b)

On first boot (no completion marker) the API serves only the wizard UI,
`GET /health` (always 200), `GET /readyz` (503 `{"setup_complete": false}`),
and the setup routes; every other API route answers 503 `setup_required`
and the jobs WebSocket is closed pre-setup (code 1013, retry later). The
SPA redirects any non-Settings route to `/settings`, where the wizard
lives. Routes:

- `GET /setup/status` - no token needed, loopback `Host` only while
  incomplete. Returns secret-free facts only: `setup_complete`, the live
  endpoint/bucket/region/addressing when configured,
  `access_key_present`/`secret_key_present` booleans, and the model
  download fields `models_state`/`models_total`/`models_done`/
  `models_current`/`models_error_code`.
- `POST /setup/test-s3` - read-only `HeadBucket` probe of the submitted
  values (blank key fields fall back to the stored volume secrets),
  persisting nothing. Returns `{ok, error_code}` with `error_code` in
  `unreachable|bucket_not_found|access_denied|invalid_request|not_configured`.
- `POST /setup/complete` - same probe (skipped with `force: true`, the
  save-anyway hatch), then downloads, verifies, and uploads the pinned
  model artifacts to the bucket's `models/` prefix, and only after that
  succeeds writes, in order: the secret files
  `/config/secrets/s3_access_key|s3_secret_key` (0600, atomic), settings
  without the marker, settings with `setup_completed_at` (the marker is
  what `setup_complete` reads, written only after the model
  download/upload succeeds), and finally deletes the setup token. If the
  model download/upload fails, setup stays incomplete (no marker) with
  the token still valid: retry completion from the wizard. Blank key
  fields keep the stored secret; blank with nothing stored is
  an error on first setup.

Both POSTs require the one-time token generated to `/config/setup.token`
(0600) on first boot - retrieve it host-side, e.g.
`docker compose exec api cat /config/setup.token`; it is never logged -
sent as `X-Setup-Token`, plus a loopback-only `Host`
(`localhost`/`127.0.0.1`/`[::1]`; use localhost or an SSH tunnel).
After completion all of `/setup/*` returns 404: re-setup and S3 secret
rotation are host-side operations (replace the volume secret files, or
reset the volume), never web endpoints. The Settings page reads the
same secret-free facts post-setup from `GET /api/settings/s3`
(including the `models_state`/`models_total`/`models_done`/
`models_current`/`models_error_code` fields). For already-configured
installs, `POST /api/settings/download-models` retries the same model
download+upload: it returns status, or 422 when already running or
failed.

A `Host`-header allowlist (`DOSSIER_TRUSTED_HOSTS`, comma-separated,
bootstrap/env-only - never persisted, never wizard-writable) rejects
untrusted hosts with 400 as a DNS-rebinding defense; loopback names are
always permitted, and the defaults also include `testserver`/`test`,
the Starlette/httpx in-process transport hostnames that cannot occur on
a real network path. A request with **no** `Host` header at all is rejected
fail-closed like any untrusted host (400 `InvalidHost`, WebSocket close 1008):
real HTTP/1.1 clients and the Compose healthcheck (which probes `/health` via
`127.0.0.1`, sending a trusted loopback `Host`) always carry one, so nothing
legitimate changes — but a bare TCP/`Host`-less probe will look like a 400,
not a routing failure.

Worker pickup boundary: jobs and every newly constructed object store
resolve S3 config live (`resolve_s3_config`), so completing setup needs
no API/worker restart for job execution. Model-cache materialization at
worker startup is the one startup-only step: if setup completes while a
worker is already running (or credentials rotate), restart that worker
so models materialize from the bucket.

Migration credential: the `migrate` compose service loads no env file at all.
It gets the same passwordless `DOSSIER_DATABASE_URL` +
`DOSSIER_DATABASE_PASSWORD_FILE` shape as the app services; dev reuses the
one `postgres_password` secret, and `app/config.py` injects the password
into whichever URL migrations actually use (`DOSSIER_MIGRATION_DATABASE_URL`
when set, else `DOSSIER_DATABASE_URL`). Production role separation is a
compose override mounting a dedicated DDL-role secret (see the comment on
the `migrate` service in `compose.yaml`).

### S3 capability record (Phase 0 provider spike)

Backend media storage is migrating to an external provider-agnostic S3 bucket
(see the migration plan). Nothing may assume a provider-variable behavior
until this spike verifies it against the configured endpoint: anything marked
**UNVERIFIED** below must be feature-detected or fail closed in the
`ObjectStore` adapter (Task 2).

How to run it (boto3 is a base app dependency since Phase 1; the spike still
runs standalone):

```bash
export DOSSIER_S3_ENDPOINT_URL=https://truenas.elad.net:9000
export DOSSIER_S3_BUCKET=<bucket>
export DOSSIER_S3_REGION=us-east-1
export DOSSIER_S3_ACCESS_KEY_FILE=/path/to/access-key.txt
export DOSSIER_S3_SECRET_KEY_FILE=/path/to/secret-key.txt
uv run --with boto3 python tools/spike_s3.py --check-config
uv run --with boto3 python tools/spike_s3.py --format json
uv run --with boto3 pytest tests/test_s3_spike.py -q -rs
```

Env-pair credentials (`DOSSIER_S3_ACCESS_KEY_ID` /
`DOSSIER_S3_SECRET_ACCESS_KEY`, `AWS_*` as fallback) work instead of the file
pair; `DOSSIER_S3_ADDRESSING_STYLE=path|virtual|auto` defaults to `path`
(the spike does not create the bucket). Every object/upload lives under a
unique `spike-<uuid>/` prefix and is deleted in a `finally` cleanup, even on
failure paths. The report records credential *presence* only, never values.
Exit codes: `0` no FAIL probes, `1` at least one FAIL, `2` cannot run
(missing config or no boto3). `--pagination-keys` defaults to 1005 (creates
and deletes that many small keys). The gated tests skip cleanly with no
endpoint env, mirroring the real-model ASR pattern.

**Status on 2026-12-10: the configured endpoint has NOT been tested.** This
host had no `DOSSIER_S3_*` env set and no `docker/rclone/rclone.conf`
(gitignored; only the README example exists), so no credentials were
available for `https://truenas.elad.net:9000` or any other endpoint. Every
"configured endpoint" cell below is therefore **UNVERIFIED** — the deliverable
of this phase is the harness, the gated tests, and this record. Do not
transfer the local-mock results to a real provider.

Harness validation (not endpoint evidence): against a disposable loopback
[moto](https://github.com/getmoto/moto) mock S3 server the full spike ran
13 PASS / 1 UNVERIFIED (versioning off in the mock bucket) / 0 FAIL and the
gated tests passed (14 passed, 1 skipped). Observed *on moto only*: `If-None-Match`
rejection with 412 `PreconditionFailed` and original preserved; 400
`EntityTooSmall` for a sub-5 MiB non-final part; parts invisible until
Complete, listed while in progress, abort discards; 1005-key pagination
exhaustive over 5 pages (`MaxKeys=250`); immediate listing visibility;
concurrent PUT/DELETE final listing matched in this single observation;
`LastModified` tz-aware UTC, 1.0 s delta over ~1 s spacing; valid/suffix/
partial ranges (`bytes=14-100` clamped) and beyond-EOF 416 `InvalidRange`;
copy and overwrite-copy replaced the body; DELETE of a missing key was a
no-op; cleanup removed everything (mock tracks versions internally, so the
mock cleanup deleted 23 versions). Moto implements AWS semantics by design —
none of this proves the configured provider behaves the same way.

| Probe | Configured endpoint | Local moto mock (validation only) | Task 2 constraint |
|---|---|---|---|
| HeadBucket with the shared key | UNVERIFIED | PASS | Startup with an `s3` backend must fail closed when the config is incomplete or the bucket is unreachable. |
| Basic PUT/GET/HEAD/DELETE round-trip | UNVERIFIED | PASS | Verify bytes and HEAD size after PUT; never trust existence alone. |
| Conditional create (`If-None-Match: *`) | UNVERIFIED | PASS (412, preserved) | **Feature-detect or fail closed.** Do not assume rejection until verified; the export no-overwrite rule needs a DB claim/lock fallback. |
| Multipart: min part size | UNVERIFIED | PASS (400 `EntityTooSmall`) | Use ≥5 MiB non-final parts until verified otherwise. |
| Multipart: invisible until Complete, listed in progress, Abort discards | UNVERIFIED | PASS | Publish only at Complete; HEAD-verify after Complete; abort in shielded cleanup plus a `ListMultipartUploads` sweep. |
| Listing: immediate visibility after PUT | UNVERIFIED | PASS | Do not build read-after-write assumptions on it without re-verification. |
| Listing: pagination >1000 keys exhaustive | UNVERIFIED | PASS (1005 keys) | Exhaust every page via continuation tokens; any list error or truncated page without a token ⇒ GC aborts, zero deletes. A prefix scan is never a snapshot. |
| Listing under concurrent PUT/DELETE | UNVERIFIED | PASS (single observation) | Recorded observation only — no consistency guarantee may be assumed. Re-HEAD GC candidates against the listing snapshot. |
| `LastModified` granularity/timezone | UNVERIFIED | PASS (tz-aware UTC, 1.0 s delta) | Server clock: parse tz-aware, allow skew, never order sub-second events. |
| Range GET valid / suffix / beyond-EOF | UNVERIFIED | PASS (416 `InvalidRange`; partial clamped) | Synthesize the JSON 416 from HEAD size near the boundary and handle both error and clamped shapes until verified. |
| HEAD fields, ETag format | UNVERIFIED | PASS (quoted, opaque) | ETag is opaque on every provider — record its shape, never use it as a content hash (SHA-256 stays authoritative). |
| Server-side CopyObject + overwrite-copy | UNVERIFIED | PASS | HEAD-verify the destination (size, and SHA-256 where the row has one) after copy; do not assume overwrite-copy is atomic. |
| DELETE of a missing key | UNVERIFIED | PASS (no-op) | Handle both no-error and error shapes and classify until verified. |
| Versioning / delete markers | UNVERIFIED | UNVERIFIED (mock bucket versioning off) | Probe `GetBucketVersioning`; when enabled, list versions, delete by `VersionId`, and never assume DELETE erases history. |
| Cleanup of spike objects/uploads | UNVERIFIED | PASS | Spike/GC cleanup must abort uploads and delete versions, then re-list to confirm empty. |

The spike client defaults (SigV4, path-style addressing, checksum headers
only when required) are hypotheses for S3-compatible stores, not verified
provider facts; re-running the spike against the configured endpoint (and
flipping `DOSSIER_S3_ADDRESSING_STYLE` if needed) is a Task 2 prerequisite
before any behavior above is relied on.

**Phase 5 re-run (2026-12-10): still UNVERIFIED.** The gate re-ran
`uv run python tools/spike_s3.py --check-config` on this host: it reported
`ready: false` (exit 2) with `DOSSIER_S3_ENDPOINT_URL`, `DOSSIER_S3_BUCKET`
and both credential sources missing - no endpoint env or key files exist
here, exactly as in Phase 0. No probe could run against a real endpoint,
so every configured-endpoint cell above remains **UNVERIFIED**,
`conditional_put` stays `False` in the S3 adapter, and the export
no-overwrite lock arbiter remains the production path (conditional PUT
stays available only where a backend reports the capability). Do not
flip the flag until a run against the operator endpoint records PASS for
`conditional_create_if_none_match`. Nothing else in Phase 5 depends on
the unverified behaviors beyond what the record already constrains.
(Superseded for the flag itself by the Phase 1 conditional PUT flip
below, on the RustFS evidence.)

**RustFS local verification (2026-12-10): PASS on a real S3-compatible server.**
Against a disposable RustFS instance (`rustfs/rustfs:latest`, loopback
`http://127.0.0.1:9000`, bucket `dossier-test`, throwaway credentials): the
full spike ran **13 PASS / 0 FAIL / 1 UNVERIFIED** (versioning off in the
test bucket) and the gated suite passed (18 passed, 1 skipped). Verified on
RustFS specifically: conditional create (`If-None-Match` → 412
`PreconditionFailed`, original preserved), multipart minimum part size
(sub-5 MiB non-final part → 400 `EntityTooSmall`; the adapter's 8 MiB
default part size is safely above the minimum), parts invisible until
Complete and listed in progress, immediate listing visibility, >1000-key
pagination exhaustive (1005 keys), single-observation concurrent
PUT/DELETE consistency, `LastModified` tz-aware UTC (~1-2 s granularity,
millisecond fraction in listings), valid/suffix ranges and beyond-EOF
`InvalidRange` 416, server-side copy incl. overwrite-copy, idempotent
DELETE of a missing key, and confirmed-empty cleanup. The production
`S3ObjectStore` adapter was also exercised directly against RustFS
(small PUT/HEAD/range slice, 11 MiB multipart PUT at 5 MiB parts,
listing, cleanup), and its conditional-put path was proven with the
capability enabled in-process: first PUT succeeds, second raises
`StorageAlreadyExistsError`, original object preserved. The shipped
adapter keeps `conditional_put=False` (the export lock arbiter remains
the default path) because this record is per-endpoint: flip the flag in
`app/storage/s3.py` only for deployments whose endpoint has a PASS
`conditional_create_if_none_match` row here, and re-run the spike for
any other provider before relying on it.

**Phase 0 spike refresh (2026-12-10, S3-only plan Task 1): extended probes
against the same local RustFS instance.** The harness gained probes for
default-checksum acceptance (single-PUT and multipart), conditional writes
racing a concurrent DELETE (the AWS 409 case), conditional
`CompleteMultipartUpload`, pagination after deletes, a versioning-off
erase check on the main bucket, and - via the new optional
`DOSSIER_S3_VERSIONED_BUCKET` env var pointing at a throwaway bucket with
versioning Enabled (`dossier-test-v` here; `dossier-test` itself stayed
unversioned) - delete-marker semantics including conditional create
against a delete-marker current version. Full spike runs (20 probes incl.
cleanup) under all three addressing styles each came back **20 PASS /
0 FAIL / 0 UNVERIFIED** (exit 0), and the gated suite against RustFS
passed (**25 passed, 1 skipped** - the skip is the no-boto3 dependency
test). Verified on RustFS specifically:

- **Addressing styles:** `path`, `virtual` and `auto` all pass the full
  spike. Virtual-hosted addressing worked at `http://127.0.0.1:9000` on
  this host (Windows resolves `<bucket>.127.0.0.1` as loopback); that says
  nothing about a LAN-IP endpoint without wildcard DNS resolving
  `<bucket>.<host>`, so the adapter's hardcoded path-style
  (`app/storage/s3.py`) remains the portable default and any virtual/auto
  deployment still needs its own spike row.
- **Default checksums (botocore/boto3 1.44.22):** with the checksum knobs
  omitted (current defaults, `when_supported`), RustFS accepted the
  writes: single PUTs and per-part multipart PUTs carried `CRC32`
  (PUT/part responses returned `ChecksumCRC32`; HEAD echoed no checksum
  fields and Complete returned none), bytes verified. `CRC64NVME` was
  **never sent**: it requires the `botocore[crt]` extra, which is not
  installed here, so the explicit-algorithm probe failed client-side
  (`MissingDependencyException`) before any request. RustFS acceptance of
  CRC64NVME is therefore **UNVERIFIED**; the adapter's
  `when_required` pinning is unaffected either way, and SHA-256 stays the
  only content authority.
- **409 concurrent-delete:** 24 barrier races across the three runs (plus
  4 in the gated suite) were all coherent - every conditional PUT that
  raced a DELETE returned 412 `PreconditionFailed` with the key absent
  afterwards; **409 was not reproduced** on this single-node endpoint.
  409 handling stays fail-closed: conditional-write callers must still
  treat a 409 as "retry the whole write", per AWS semantics, until an
  endpoint records otherwise.
- **Conditional multipart Complete:** PASS as an observation (missing-key
  complete with `If-None-Match: *` succeeded; existing-key complete
  returned 412 with the original preserved), so RustFS implements
  conditional `CompleteMultipartUpload`. Recorded for Task 2 only; the
  conditional-PUT flip there is an operator decision and is not gated on
  this observation.
- **Versioning off (main bucket):** DELETE erases - HEAD 404 after
  delete and zero version/delete-marker entries for the key.
- **Versioning on (scratch bucket):** PUTs return `VersionId`; after two
  PUTs and a bare DELETE both object versions remain listed, the delete
  marker is latest, and HEAD is 404. Conditional create
  (`If-None-Match: *`) against that delete-marker current version
  **succeeded** and the new body verified - RustFS treats a delete
  marker as "no live object" for conditional PUT. Cleanup deleted every
  version by `VersionId` and re-listed empty.
- **Pagination after deletes:** 1005 keys created, every third deleted
  (335), then the 670 survivors paginated exhaustively (`MaxKeys=250`,
  3 pages) with no duplicates, gaps or extras. Deleting 25 keys
  mid-pagination (observational stage): all 25 still appeared in the
  listing, no survivor was missed and nothing duplicated - listings are
  not snapshots, so GC still re-HEADs candidates as recorded above.

Residual fail-closed items after this refresh: **409 reproduction
UNVERIFIED**, **CRC64NVME acceptance UNVERIFIED** (needs `botocore[crt]`
to even send), and the operator's configured endpoint remains
**UNVERIFIED** - every result above is the local RustFS instance only
and does not transfer to another provider. No production code changed in
this task (`conditional_put` stays as shipped until Task 2).

**Phase 1 conditional PUT flip (2026-12-10, S3-only plan Task 2):** the
adapter now reports `conditional_put=True` on the strength of the RustFS
record above (single PUT and conditional multipart Complete both verified:
412 `PreconditionFailed` with the original preserved). `put_conditional`
threads `IfNoneMatch="*"` through the existing size routing - the
single-part PUT, the unknown-size spool, and the multipart
`CompleteMultipartUpload` (with the usual shielded abort of a rejected
upload and HEAD-verify after Complete) - instead of a single-part-only
contract. A 412 maps to `StorageAlreadyExistsError`; a 409 Conflict (the
concurrent-delete race; not reproduced on RustFS) maps to a plain
fail-closed `StorageError`: conditional-write callers retry the whole
write and never silently retry a multipart Complete. The export publish
no longer branches on the capability: the invented episode-lock arbiter
is deleted and the sidecar marker is always published with a conditional
PUT (conflict → `ConflictError`, the loser's generation media is deleted
shielded, and the winner's marker is never touched). The evidence above
remains per-endpoint - the operator's configured endpoint is still
UNVERIFIED, so re-run the spike before relying on this against another
provider; the 409 mapping above is the fail-closed contract until an
endpoint records otherwise.

### Object store (Phase 1): `app/storage/` + resources

`app/storage/` is the adapter every later phase consumes:
`S3ObjectStore` (boto3, a base dependency) is the only adapter — the
filesystem adapter it shipped beside was deleted when S3 became the only
backend (its semantics were: atomic publish via sibling temp + `os.replace`,
conditional create via `O_EXCL`, listing never follows symlinks). The async protocol is `head`, `get_stream`/`get_range`,
`put_stream` (SHA-256 computed while streaming; multipart with ≥8 MiB parts
above a 64 MiB threshold, aborted from shielded cleanup when cancelled or
failed, and HEAD-verified after Complete), `put_conditional`, paginated
`list` (prefix + delimiter, exhausted page by page), `delete` and `copy`
(HEAD-verified). Provider ETags are opaque and never compared to the
SHA-256 values rows store.

Capability flags encode the record above. The S3 adapter reports
`conditional_put=True` (the Task 2 flip, on the RustFS verification in
the Phase 0 refresh above; the operator's production endpoint is still
UNVERIFIED, so re-run the spike for any other provider before relying on
it): `put_conditional` sends `IfNoneMatch="*"` on the single PUT and on
multipart Complete alike through the normal size routing, a 412 maps to
`StorageAlreadyExistsError`, and a 409 Conflict maps to a plain
fail-closed `StorageError` (the caller retries the whole write). A
provider rejection at runtime always surfaces as a domain error with a
fixed, secret-free message.

The single shared key is delivered as file secrets, mirroring
`postgres_password` but living on the config volume rather than the host:
the setup wizard writes `/config/secrets/s3_access_key` and
`/config/secrets/s3_secret_key` (mode 600). `api` mounts the config volume
read-write in order to write them; `worker`, `worker-gpu`, `filmcraft` and
`train` mount it read-only - never `filmcraft-web`, which stays
credential-free, and never `postgres` or `migrate`. `app/config.py` reads
the key from those files (never from environment values, never logged);
host runs may instead point `DOSSIER_S3_ACCESS_KEY_FILE` /
`DOSSIER_S3_SECRET_KEY_FILE` at local key files as the env override layer.
With no endpoint/bucket/key files configured the app boots into setup mode
instead of failing (see the wizard contract above); an explicitly set but
unreadable/empty key file is broken config and still raises.
**Accepted risk, stated plainly:** one pair serves every backend service,
so any of them can read, write and delete the whole bucket; there is no
per-service least privilege in v1. Revisit only if the localhost/VPN
posture changes. The base `compose.yaml` mounts **no** host S3 secret:
the wizard writes the pair onto the config volume, so a first
`docker compose up` needs no dummy secret files.

Fresh installs are bucket-first: resources are uploaded through the API into
bucket keys, so no copy step exists. (The former one-time cutover copy tools
were deleted with the legacy-volume migration — see the cutover note below.)

### Object store (Phase 2): episode workspaces (`datasets`)

The writable episode workspace lives
on the bucket behind the same single key and config rules,
under a `datasets/` prefix: keys are `datasets/<episode.workspace>/` plus the
exact former local suffixes (`analysis/edit/revisions/000001.fcproj`,
`analysis/voiceprints.json`, `labels/...`), so workspace-relative paths stored
in rows mean the same thing on the bucket as they did on the retired local
tree. (Phase 2 moved only derived workspace data; managed masters followed in
Phase 4 below.)

Publish protocols per site (each documented in its module):

- **Edit revisions** PUT to unique staging keys outside any transaction, then
  a short row-lock transaction re-checks the head, copies revision and then
  manifest to their immutable final keys, and inserts the row. Losers delete
  staging and never copy; readers resolve via DB rows and SHA-verify bytes.
- **Analysis JSON and thumbnails** are single PUTs to their final keys (the
  bytes are rendered locally first; ffmpeg still needs local scratch).
- **Labels** publish a generation: data files under `labels/<generation>/`,
  `labels/manifest-<generation>.json` (same payload with per-file digests, plus
  the generation id), then the `labels/current` pointer PUT last. Readers go
  pointer -> manifest -> files and never list the prefix, so a torn generation
  is invisible.
- **Speaker FLACs** are stored once at `analysis/audio/<source>.flac` with a
  `<file>.flac.json` sidecar (`sha256`, `size_bytes`). Validity is HEAD size
  against the sidecar plus the local working copy's digest - never existence
  only; a mismatch re-extracts and re-PUTs. Decode reads the validated local
  working copy.
- **Transcript/SRT** publish generation objects
  (`analysis/transcript/gen-<n>.json`, `analysis/captions/gen-<n>.srt`) and the
  episode-lock transaction flips `transcript_generation` + both digests
  (migration 0014). Rollback is not flipping; the build finish pass resolves
  the SRT through the pointer and stages the remapped copy as before.

Legacy rows without a recorded workspace resolve by HEAD-ing
`episode.toml` at ancestor prefixes (nearest first, the datasets root
included). Ingest still writes the local `episode.toml` mirror on scratch and
PUTs it as an object for training-discovery parity. The listing-based GC
(Phase 5 below) replaced this phase's interim "unavailable in s3 mode" skips;
a backend whose store cannot be built still fails closed with a warning and
zero deletes. The endpoint capability caveats above apply unchanged;
conditional PUT is enabled since the Task 2 flip (412 → already-exists,
409 → fail-closed `StorageError`), and no code path in this phase depends
on it.

### Object store (Phase 3): deliverables (`exports`)

Rendered exports, browser proxies and the Pensieve handoff live on the
same bucket behind the same single key, under an `exports/` prefix.
FilmCraft/ffmpeg still render to local scratch (they need seekable files);
only the publish and the reads move. An export download requires its
`.json` sidecar marker - media without a sidecar is a uniform 404 (no
existence leak).

Publish protocols (each documented in its module):

- **Exports** PUT media to a unique generation key
  (`exports/<episode>/<revision>/generations/<gen>/<name>`), then PUT the
  sidecar at the final key **last** as the publish marker, carrying the
  generation id. Readers resolve marker -> generation only. The
  no-overwrite rule is the conditional PUT (`IfNoneMatch="*"` on the
  marker PUT; since the Task 2 flip every backend reports it, and the
  earlier episode-lock arbiter is deleted - no transaction is taken).
  Losers delete their generation object shielded, conflict cleanly, and
  never touch the winner's marker.
- **Proxies** use the same shape with replace semantics: generation media
  plus a sidecar PUT last; the marker flip is the replacement, and the
  previous generation stays readable for in-flight session readers. The
  reuse gate reads the sidecar from the store and probes materialized
  bytes from a worker-local temp (deleted in `finally`, never persisted);
  gate semantics are unchanged.
- **QC stills** (build gate and on-demand render) publish a generation
  under the workspace QC prefix: stills, `manifest.json` digests, then the
  `current` pointer (the labels pattern). The build publish stays
  best-effort (redacted log, never fails the build).
- **Pensieve** builds its tree locally (SQLite seed included), then PUTs
  it to `exports/pensieve/<slug>/generations/<gen>/` with `manifest.json`
  last in the generation and a `current` pointer after it. There is no
  download API - retrieval is manual against the same endpoint/bucket:
  read the pointer object `exports/pensieve/<slug>/current` (its body is
  the generation id), then sync that generation prefix and verify the
  digests in its `manifest.json` before importing into Pensieve:

  ```sh
  GEN=$(aws --endpoint-url "$DOSSIER_S3_ENDPOINT_URL" s3 cp \
    "s3://$DOSSIER_S3_BUCKET/exports/pensieve/<slug>/current" -)
  aws --endpoint-url "$DOSSIER_S3_ENDPOINT_URL" s3 cp --recursive \
    "s3://$DOSSIER_S3_BUCKET/exports/pensieve/<slug>/generations/$GEN/" \
    ./pensieve-handoff/
  ```

  Credentials come from the same key files as the app
  (`DOSSIER_S3_ACCESS_KEY_FILE`/`DOSSIER_S3_SECRET_KEY_FILE`, exported as
  `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`); an `rclone copy` from an
  `s3` remote configured for that endpoint/bucket with the same
  `exports/pensieve/<slug>/generations/$GEN` paths is equivalent. The job
  result states the generation written. A Pensieve tree copied by the
  cutover tool from a local-mode exports root lands verbatim at
  `exports/<slug>/` instead (no pointer was ever published for it) and is
  retrieved from that prefix the same way.

All media routes stream through the API with the unchanged range
contract (drop-to-200 for malformed/multi-range, HEAD header-only, JSON
416 + `Content-Range`). Validators are narrower than the earlier "application
ETags only" claim: **show-resource files and resource thumbnails keep app
ETags** (`"<sha256>"` / `"thumb-<sha256>"`, with 304s), while **episode media,
face-track thumbnails and export/editor-session media are Last-Modified-only**
(no `ETag`, no 304 — `If-Range` falls back to the date). Provider ETags are
never sent to clients on any route. Episode playback prefers
the bucket speaker-FLAC cache object (sidecar HEAD-gated, bucket-master
fallback; an unconverted reference master has no bucket object and fails
visibly), editor-session media serves bucket proxies with
master fallback, editor-session resources stream bucket blobs (closing
the Phase 2 omission - sessions bind the canonical resources-dir path
while the bytes come from the store), and export downloads resolve
through the marker with `no-store`. No presigned URLs anywhere; the
editor token never reaches a bucket URL. The exports GC sweep is
listing-based since Phase 5 (below).

### Object store (Phase 4): managed masters + working-set cache

**Managed** episode media also
lives in the bucket. Ingest still stages, discovers, probes and hashes on
the local staged tree exactly as before; the materialize step then PUTs
each file (hash captured during the PUT stream) to
`datasets/shows/<show>/<episode>-<episode_uuid>/angles|audio/<file>`,
mirroring today's managed layout, and the existing pending -> ingesting ->
PUT -> persist order stands, so a failure mid-PUT leaves no DB-visible
episode (the partial prefix is listed and deleted, the episode marked
failed). The workspace suffix is the episode row's UUID: the pending row
exists before any PUT, so the prefix is unique per episode by construction
- same-slug concurrent ingests get different rows and can never interleave
into one prefix (the local mkdir-loop arbitration is unchanged in local
mode). `episode.toml` is PUT as an object and mirrored locally for
training-discovery parity, as in Phase 2. Reference-episode masters enter
the bucket too once imported: at creation (PUT from the read-only root,
registered managed), via re-ingest of a ready reference episode, or
afterwards via `tools/import_reference_masters.py` (see "Importing
reference masters" above); until converted they exist only on their
read-only media roots and app paths fail visibly on the missing bucket
object.

Subprocess consumers cannot read bucket objects, so jobs materialize their
pin set into the bounded working-set cache (`app/storage/cache.py`,
`DOSSIER_STORAGE_CACHE_DIR` default `/data/workcache`,
`DOSSIER_STORAGE_CACHE_MAX_BYTES` default 32 GiB = two maximal 16 GiB
uploads: one whole large episode plus residency headroom). The cache root
mirrors bucket keys (`<cache>/datasets/...`, `<cache>/resources/...`), so
the paths a FilmCraft build passes to `file.import` are exactly the paths
a later export/render/QC re-materializes before opening the stored
revision. Fills download to a sibling temp, fsync, verify, then
`os.replace`. **Validity is HEAD (size + etag/last-modified) plus SHA-256
where the row has one - never existence-only**; a corrupt or replaced
entry is refetched or rejected. Managed masters are immutable
post-ingest by construction, and unconverted reference masters never
enter the cache (converted ones are managed masters now), so no
stale-master path exists for either regime.

Jobs pin their working set for their duration: services share one
process-wide cache instance per `(root, cap)`, so concurrent jobs in a
worker (`max_jobs=4`; `filmcraft` runs one) sum in-process pin refcounts
against each other. Because the workers share one volume across
containers, every pin also writes a lease file under
`<cache>/.leases/` (path-digest named) whose mtime a heartbeat refreshes
while held (defaults: 300 s TTL, 60 s heartbeat); `evict()` in any
container honors every fresh lease and reaps stale ones, so container A
cannot unlink a file container B is mid-run on, and a dead holder's
files become evictable at most one TTL after its last heartbeat.
Preflight sums HEAD sizes (against the byte cap, other in-process pins,
and free disk) and fails before any CLI launch if the set cannot fit -
never mid-render with ENOSPC. Eviction is LRU over unpinned,
unleased files at job start/end and on capacity pressure, counts-only
logging. **Volume sizing:** each container enforces the cap
independently, so size the `workcache` volume for the *sum* of the Tier 2
per-container caps of the cache-using services (worker + worker-gpu +
filmcraft: 96 GiB at the 32 GiB default), plus headroom for the scratch the
other services keep on the same volume: `api` uses it only as ephemeral
scratch and `train` only for staging scratch (`/data/runs/.training-scratch`,
bounded by `DOSSIER_TRAINING_SCRATCH_MAX_BYTES`, not by this cap) — neither
pins masters through the Tier 2 cache, so neither is in the cap sum. Lower
the per-service `DOSSIER_STORAGE_CACHE_MAX_BYTES` accordingly.

Export/render pin sets are **derived from the stored revision**, not the
whole episode: the effective `File.path` of every media item (the
`saved_media_paths` override wins, as in editor translation) maps to its
bucket key and digest-checked row. Revisions importing a subset pin
only that subset. After pinning, every embedded absolute path is
verified to exist on this worker; a local-era datasets path missing on
disk gets a job-scoped exact-path copy (removed on release) so the
verbatim staged project resolves cross-era, and anything still missing
fails pre-CLI with a domain error naming counts and file names only.
Build resource pinning is likewise narrowed to what selection can pick
(first active row per single-use kind, every active SFX row). The
`workcache` volume mounts RW at `/data` in `worker`, `worker-gpu`,
`filmcraft` and `train` (`worker`/`worker-gpu`/`filmcraft` pin their Tier 2
cache under `/data/workcache` there; `train` uses the volume only for its
staging scratch, separately bounded) and also in `api`, which uses the volume only as
ephemeral scratch and streams bucket objects itself — it operates no
working-set cache: episode playback prefers the bucket speaker-FLAC object, falls back to
the bucket master, and an unconverted reference source fails visibly on
its missing bucket object (converted ones stream their bucket master like
any managed source);
editor-session master fallback streams the bucket master the same way
(its proxy gate reconstructs source facts from the proxy sidecar
instead of probing a master the API cannot materialize). The cache is
derived/ephemeral: deleting the `workcache` volume is a non-event (the
next job re-materializes), and it is never backed up.

**Cache-dir immutability.** `DOSSIER_STORAGE_CACHE_DIR` is effectively
immutable once any s3-era revision exists. Stored revisions embed the
absolute cache paths (`<cache>/datasets/...`) minted at build time, and
export/render derivation recognizes a cache-era path only under the
*current* cache root; the exact-path copy that rescues a missing file
applies only to datasets-era (local-tree) paths, never to cache-era
ones. Pointing the variable at a new root therefore strands every
s3-era revision (its embedded media resolves nowhere and the job fails
pre-CLI), while new builds happily embed the new root. Migrate the
volume by recreating it at the *same* container path; do not rename
the setting.

### Object store (Phase 5): models, runs/train, listing GC, cutover

The models and runs roots complete the five roots, all on the one bucket.
With a fake store the full lifecycle (ingest → analyze → transcribe →
build → export → GC) runs in tests.

**Models.** Artifacts live under the `models/` prefix mirroring their
`models_dir`-relative paths (ONNX files, sherpa trees, whole
faster-whisper snapshot directories). Completing the setup wizard
downloads, verifies, and uploads the pinned artifacts to their bucket
keys after the usual pin checks, verifying the streamed SHA-256 per
object; for already-configured installs,
`POST /api/settings/download-models` retries the same download+upload.
`tools/fetch_models.py --upload-to-s3` remains available to operators
as a CLI wrapping the same app service and PUTs every present, verified
artifact (including a locally exported `asd.onnx`) to its bucket key. Workers
materialize the configured files and snapshot trees into `models_dir` at startup
(`app/storage/models.py`, the Tier 2 cache rooted at `models_dir`:
temp download, HEAD+SHA validity, `os.replace`); a missing bucket copy
fails worker startup instead of the first job. Startup materialization
is queue-agnostic - every worker process (including the `edit`/
`filmcraft` worker, which never loads ASR/voice models) materializes
the full configured set, so a missing ASR tree in the bucket breaks
filmcraft startup too. That fail-closed coupling is deliberate: keep
the bucket's model set complete for every worker sharing the settings,
or give queues that must start independently their own settings. Backend constructors keep
receiving the same local settings paths. `Model.path` rows resolve as
before for local files - absolute paths are host files in every mode,
relative paths read under `models_dir` - and in `s3` mode a relative row
(`voice.onnx`, or a full `models/voice.onnx` key) is materialized through
the download cache, SHA-verified against `metrics["sha256"]` when the
row records one (Pensieve weights use this; legacy absolute rows are
unchanged and never looked up in the bucket). Paths pinned outside
`models_dir` by an explicit `DOSSIER_*_MODEL_PATH` stay host files and
are never uploaded.

**Runs + train.** Training stages locally, then PUTs the run tree to
`runs/<kind>/<run>/…` and exported artifacts to `models/<filename>`
(metrics and the model row carry those bucket keys and the usual
SHA-256 lineage). Model files upload siblings-first with the artifact
itself **last** (it is the publish authority): a mid-set failure quietly
deletes every uploaded model key plus the run prefix (shielded cleanup;
prefix deletes verify per-object errors and re-list to empty) before the
error propagates, so no mixed generation ever serves. Staging scratch is
removed after the job. The ruling for training *input* discovery:
**listing-based discovery + per-episode materialization**, not a
whole-tree mirror and not a pure listing rewrite. The loaders
(OpenCV seek sampling, ffmpeg decode) need seekable local files, so
masters must be downloaded anyway; but only discovered episodes (prefixes
holding an `episode.toml`) are materialized - stray objects never enter
the train container - and eval_run takes just `episode.toml` + the RTTM
labels. Both corpus and eval materialization resolve the s3 labels
pointer (`labels/current`, manifest generation verified) and flatten
only the current generation's files onto `labels/<file>`, so stale
verbatim top-level copies (e.g. from a byte-for-byte datasets cutover)
never shadow a published generation; episodes with no pointer keep the
historical verbatim layout. Materialization is preflight-bounded: summed listing sizes must
fit `DOSSIER_TRAINING_SCRATCH_MAX_BYTES` (default 64 GiB) or the job
fails before downloading anything. In `s3` mode the bucket is
authoritative: an explicit local `datasets_dir` never shadows it.
Discovery lists `datasets/` keys exhaustively, so episode keys match the
local glob exactly. Training
cannot import `app/`, so `training/dossier_training/storage.py` is its
own minimal sync client (boto3 added to the training environment; same
file-secret delivery, same env switches) - the separation is intact in
both directions.

**Listing GC (final contract).** Both sweeps keep the Task 20 fail-closed
rules, translated to listings; `docs/storage.md`'s earlier "both or
neither" export contract is restated for objects as follows:
exhaustive paginated listing per prefix *before* any delete (any list
error, unresolved workspace, unreadable manifest or marker ⇒ abort the
sweep, zero deletes, path-free warning); references are all
`show_resource` rows (active **and** archived: SHAs + exact keys) plus
every revision-manifest object discovered via DB `episode.workspace`
values (legacy rows HEAD-walk `episode.toml`); age is `LastModified`
(server clock - never order sub-second events on it) with the usual
windows (resources 7d / exports 30d / temps 1d); every candidate is
re-HEADed immediately before DELETE and kept unless size, `LastModified`
and version (ETag) are **all present on both sides and equal** - any
missing fact is a mismatch (keep) — so a provider whose HEAD/listing omits
ETag or `LastModified` makes the sweep delete nothing, by design. The
re-HEAD proves only that the
*object* is unchanged since the snapshot. Two residual windows remain
(collect, refresh, delete is not atomic): an upload that promotes and
commits after references are collected - narrowed by the grace window
plus a full DB/manifest reference refresh immediately before deleting,
but not eliminated (keep a non-zero grace while uploads are in flight);
and a datasets-orphan prefix gained after the refresh. The export
orphan race *is* closed: the corresponding marker is re-read
immediately before orphan-media deletion and any doubt keeps the media.
Export pairs delete
**marker-first** (the sidecar is the publish authority, so removing it
makes the unit invisible at that instant), then the generation media; a
crash in between leaves orphan media, reaped by the orphan sweep below.
Generation media with no live marker was never published (marker PUTs
last) and is swept by the temp grace; live proxies are derived data but
still marker-referenced, so retention never deletes them. Incomplete
multipart uploads are aborted once older than the temp grace (counted
in the warnings); the bucket-wide resources listing filters out the
other roots' prefixes and each `(key, upload_id)` aborts exactly once. `gc_resources` also sweeps `datasets/`
orphans: objects under a workspace prefix no live `episode.workspace`
matches (deleted episodes, failed-ingest residue), resource-grace aged,
with shallow keys (`datasets/<seg>/<file>` and up only) left alone
because their ownership cannot be decided fail-closed. Results are
counts only everywhere and both sweeps are idempotent. Where no store can
be built (settings incomplete), the sweeps fail closed with a warning and
zero deletes. There are no directories to prune in object storage;
`dirs_pruned` is always 0.

**Cutover.** `tools/copy_to_s3.py --root {resources,datasets,exports,
models,runs}` generalized the Phase 1 tool: local tree →
bucket keys, SHA-256 verified per object by re-read, idempotent on re-runs,
counts plus failing relative keys only, operator-run only. **Deleted:** the
copy tools were removed once fresh installs became bucket-first. An operator
still holding a legacy (pre-S3-only) volume can retrieve the tool from git
history (the parent of the deletion commit) and run that version against the
old trees — it is no longer maintained or tested. The `exports` root is the
one exception to the
verbatim mirror: each legacy episode pair
(`<episode>/<revision>/<name>` plus its generation-less `.json`
sidecar) is *transformed* - media PUT to
`generations/<gen>/<name>` first, sidecar + `generation` PUT last -
because the s3 reader resolves only through that marker, so a
byte-for-byte copy would 404 every pre-existing export after the
flip. The generation is discovered from an existing bucket marker
when one is present, so re-runs verify/skip (or repair in place) an
already-transformed pair instead of re-generating it; a stale
verbatim media object left by an earlier byte-for-byte copy is
removed once the transformed marker is live. Other exports-root
files (e.g. legacy Pensieve trees) still copy verbatim. A missing
source root exits 2 (an empty scan never looks like success), and a
mid-stream read failure fails only that object (`stream read
failed`), never the whole copy.

### Cutover runbook (existing deployment)

For an operator upgrading a pre-S3-only deployment. **Order matters: the copy
(step a) must run before the code swap (step b)**, because the S3-only Compose
file no longer mounts the old `datasets`/`models`/`runs`/`exports`/`resources`
volumes into the app containers — after the swap those trees are invisible to
the app (they remain untouched on disk as volumes until step e).

a. **Copy, with the pre-swap code still running** (or host-side from a
   checkout whose env vars point `DOSSIER_*_DIR` at the old trees / bind-mounted
   volume paths and `DOSSIER_S3_*` at the bucket + key files). Restore
   `tools/copy_to_s3.py` from git history into that checkout first (see
   Cutover above) — current code no longer ships it. For a
   named-volume deployment, mount the old volume read-only into a throwaway
   container instead of stopping the stack — e.g. datasets (adjust the volume
   and `--src` per root; key files are mounted read-only and referenced by
   their `*_FILE` paths, never passed as values). The throwaway container must
   use an image built from the **`dev` target** of `docker/api.Dockerfile`:
   only that target copies `tools/` into the image (the runtime target omits
   it), so build it explicitly first:

   ```bash
   docker build --target dev -t dossier-api-dev -f docker/api.Dockerfile .
   docker run --rm \
     -v dossier_datasets:/src:ro \
     -v /path/to/keydir:/keys:ro \
     -e DOSSIER_S3_ENDPOINT_URL=https://<endpoint>:9000 \
     -e DOSSIER_S3_BUCKET=<bucket> \
     -e DOSSIER_S3_ACCESS_KEY_FILE=/keys/access_key.txt \
     -e DOSSIER_S3_SECRET_KEY_FILE=/keys/secret_key.txt \
     dossier-api-dev uv run python tools/copy_to_s3.py --root datasets --src /src
   ```

   Every root must exit 0:

   ```bash
   uv run python tools/copy_to_s3.py --root resources
   uv run python tools/copy_to_s3.py --root datasets
   uv run python tools/copy_to_s3.py --root exports   # pairs are transformed, see above
   uv run python tools/copy_to_s3.py --root models
   uv run python tools/copy_to_s3.py --root runs
   ```

   Do **not** run `tools/import_reference_masters.py` here: it flips
   reference rows to managed, and while the pre-swap code is still serving
   those episodes it would read masters from the local volume that no
   longer holds them — every such episode would be unreadable for the
   rest of the window. The reference import runs post-swap in step (c),
   after the wizard has configured the bucket. (Only `copy_to_s3.py` —
   the data copy, which writes no rows — belongs pre-swap.)

   Harvest the old endpoint/bucket/region/addressing/keys by hand from the
   retired configuration into the wizard fields in step (c) — entered there,
   never committed or pasted into tracked files. No separate manual model
   upload is needed here: completing the wizard in step (c) downloads,
   verifies, and uploads the pinned model artifacts to the bucket's
   `models/` prefix before setup is marked complete; for
   already-configured installs `POST /api/settings/download-models`
   retries the same flow. `tools/fetch_models.py --upload-to-s3` remains
   available to operators as a CLI wrapping the same app service (workers
   still fail startup on a missing configured artifact).
b. **Deploy the S3-only code.** Create `secrets/postgres_password` if absent,
   then `docker compose up`. First boot lands in setup mode (empty config
   volume) even though the bucket is already populated — that is expected.
c. **Complete the wizard against the populated bucket, then import the
   reference masters.** The wizard probe is a read-only `HeadBucket` only:
   it lists and creates nothing, so it succeeds on the already-populated
   bucket exactly as it would on an empty one (the bucket itself must
   already exist). Enter the harvested fields from step (a) and complete
   setup (completion downloads/verifies/uploads the pinned model
   artifacts before marking setup complete; on failure setup stays
   incomplete with the token valid for a retry from the wizard). Only now — with
   the new code serving and the bucket configured in the persisted settings on
   the `config` volume — flip the reference
   rows (never pre-swap, see step a). Reuse the `dev`-target image from
   step (a) (the runtime image does not copy `tools/`); the throwaway
   container joins the Compose network so `postgres` resolves, takes the
   passwordless DSN plus the password *file* (the same pair `compose.yaml`
   injects into the app services), mounts the `config` volume read-only
   at `DOSSIER_CONFIG_DIR=/config` (the wizard-written settings and key
   files), and mounts each media root read-only at the path its persisted
   `media_roots` entry names (the `podcasts-media` volume and
   `/media/podcasts` below are the `compose.smb.yaml` shape — adjust the
   volume/host path and mount target per root):

   ```bash
   docker run --rm --network dossier_default \
     -v dossier_config:/config:ro \
     -v /path/to/secrets/postgres_password:/run/secrets/postgres_password:ro \
     -v dossier_podcasts-media:/media/podcasts:ro \
     -e DOSSIER_CONFIG_DIR=/config \
     -e DOSSIER_DATABASE_URL=postgresql+psycopg://dossier@postgres:5432/dossier \
     -e DOSSIER_DATABASE_PASSWORD_FILE=/run/secrets/postgres_password \
     dossier-api-dev uv run python tools/import_reference_masters.py --check-config
   docker run --rm --network dossier_default \
     -v dossier_config:/config:ro \
     -v /path/to/secrets/postgres_password:/run/secrets/postgres_password:ro \
     -v dossier_podcasts-media:/media/podcasts:ro \
     -e DOSSIER_CONFIG_DIR=/config \
     -e DOSSIER_DATABASE_URL=postgresql+psycopg://dossier@postgres:5432/dossier \
     -e DOSSIER_DATABASE_PASSWORD_FILE=/run/secrets/postgres_password \
     dossier-api-dev uv run python tools/import_reference_masters.py --dry-run
   # then the real run (drop --dry-run); project prefix per your Compose project name
   ```

   After completion and the import, restart any worker that was already
   running so its startup model materialization runs against the bucket
   (jobs/stores otherwise pick the config up live).
d. **Verify the lifecycle end to end:** ingest → analyze → transcribe →
   build → export → GC (`gc_resources`/`gc_exports` counts sane, export
   downloads resolve through their markers, playback streams masters).
e. **Back up, then retire the old volumes.** Take a consistent
   `pgdata` + `config` volume + bucket backup first. Rollback inside the
   backup window is redeploying the previous code with the old volumes
   untouched. When the window closes, retire them:

   ```bash
   docker volume rm dossier_datasets dossier_models dossier_runs \
     dossier_exports dossier_resources   # project prefix per your Compose project name
   ```

**Compose / volume retirement.** The base compose file is the only shape:
S3 is the only backend and the wizard-written config volume carries the
key pair, so `up` needs no dummy secret files and there is no opt-in
backend overlay. The former datasets/models/runs/exports/resources
volumes are deleted; the remaining `workcache` volume (mounted at `/data`)
holds only ephemeral scratch and caches (`models` download cache, `runs`
training staging, datasets/exports/resources staging). Reference-episode
masters are import-only on their read-only media roots and enter the
bucket on conversion (at creation, or via
`tools/import_reference_masters.py` after the fact); unconverted
reference rows fail visibly instead of reading from the root.

## Multi-track recordings

A video container may carry several named audio streams: the program mix plus
one isolated track per speaker. On ingest Dossier keeps the program mix out of
the microphone list (the audio streams belonging to the selected program, or the
first `default` audio stream when the container reports no programs) and creates
one `mic` source per remaining stream, using the stream's `handler_name` (or
`title`) as the source key. Untitled tracks fall back to `audio<stream index>`.
When no microphone candidates remain, the episode takes the single-source
diarization path with the program audio. It analyses only the program angle's
tracks when several angles carry the same audio, so a three-camera recording
does not become fifteen speakers.

Byte-identical angle or microphone files are one source: discovery keeps the
first and records a warning naming both paths. Different streams inside one
container are never treated as duplicates.

The first analysis extracts each speaker stream to a small FLAC under
`analysis/audio/` (disable with `DOSSIER_AUDIO_CACHE=false`) and uses that cache
for VAD, voiceprints and per-speaker playback. This avoids reading a large network container once per speaker. The
cache is derived data and can be deleted; the next analysis recreates it.

`episode.toml` remains an optional import format for unusual bundles. It is no
longer required for normal UI ingest.

Training (M6/M7) still discovers local episodes by scanning `episode.toml` and
audio paths. Reference episodes and embedded speaker streams need the local
speaker cache or an extracted FLAC before a fine-tuning run; app analysis and
playback already handle them through the cache. This is a training follow-up,
not an ingest limitation.
