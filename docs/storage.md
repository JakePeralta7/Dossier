# Storage and external media

Dossier keeps two things separate:

- **Media** — the original angles and speaker tracks.
- **Workspace** — `episode.toml`, `analysis/`, thumbnails, labels and the speaker
  audio cache.

A *managed* episode copies media into `datasets_dir/shows/<show>/<episode>/`.
A *reference* episode reads media in place from a configured read-only **media
root** and writes only the workspace locally.

## Media roots

A media root is a directory already mounted into the API and worker containers:

```toml
# DOSSIER_MEDIA_ROOTS (JSON)
[
  {"name": "podcasts", "kind": "smb", "path": "/media/podcasts"},
  {"name": "archive", "kind": "s3", "path": "/media/s3"}
]
```

Use `DOSSIER_MEDIA_ROOTS_FILE=/run/config/media-roots.json` for a file instead.
Names are lowercase letters, digits, `-` and `_`. Paths must be absolute inside
the container. `read_only` defaults to true. Never put credentials in this file.

The UI lists roots from `GET /api/storage/roots`, browses them through
`GET /api/storage/roots/{name}/browse`, and creates a reference episode by
posting `storage_root` and a root-relative `source_path`.

In the New episode dialog: choose the root, open the episode folder, then press
**Ingest episode**. Dossier creates the local workspace, detects angles and
speaker tracks, and starts `analyze_episode`. When the job finishes, **Review
lineup** shows one row per speaker; create people, assign faces, merge splits and
confirm. Re-ingesting a ready reference episode is allowed and picks up changed
files on the mount.

## Keeping Docker off C:

`compose.storage.yaml` binds the mutable volumes under `DOSSIER_DATA_HOST`
(default `D:/Dossier`):

```bash
DOSSIER_DATA_HOST=D:/Dossier \
docker compose -f compose.yaml -f compose.dev.yaml -f compose.storage.yaml up -d --build
```

It moves Postgres, Valkey, datasets, uploads, models, runs, exports and
resources. Create the directories first if your Docker version does not. This is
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
and blobs live under `resources_dir` (`DOSSIER_RESOURCES_DIR`, default
`/data/resources`), never under `datasets_dir` or `models_dir`.

The blob is content-addressed as
`<show_id>/<kind>/<sha256>/<sanitized filename>`; the row keeps the POSIX
relative path, the hash and the display filename. Uploads are staged under
`resources_dir/.staging/<uuid>/` on the same volume, copied in bounded chunks
while hashing (the per-file cap is enforced during the copy), validated, then
promoted with `os.replace`. Identical bytes in the same show and kind reuse one
blob and discard the staging copy.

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
  deletion for that run (a warning is reported) instead of guessing.
- `gc_exports` removes published export units (the media and its mandatory
  `.json` sidecar, both or neither) older than `DOSSIER_EXPORTS_RETENTION_DAYS`
  (default 30; `0` keeps every export) and stale temporary files (`.tmp-*`,
  `.staging*`, `.<name>.tmp-<uuid>`) older than a day under the exports,
  revisions and proxies roots. Canonical revisions and proxies are never
  touched.

Both kinds are in the "rerun succeeded kinds" set: a repeated request runs the
sweep again instead of returning the cached succeeded row.

Compose mounts the `resources` named volume read-write on `api`, `worker` and
`worker-gpu`. The future FilmCraft editor service mounts the same volume
read-only; it never needs write access to the catalog.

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
