# Data governance

Dossier processes **biometric data** (voices and faces) and podcast masters that may not be public.
This document states the rules the software enforces and the rules the operator must enforce.

## Consent

- `person.consent` is a JSONB record of what each person agreed to. It is part of the roster,
  not an afterthought. `app/core/consent.py` is the single reader and writer of the schema.
- Known keys: `granted` (bool), `status` (string), `scopes` (list of purpose strings),
  `granted_at`, `expires_at`, `withdrawn_at` (ISO 8601 dates) and `evidence` (free-form proof,
  such as a signed form). Unknown keys are dropped when the record is written. Evidence, dates
  and unknown keys stay in the database and never reach an export.
- The state is derived, never trusted: `missing`, `active`, `withdrawn`, `expired` or `invalid`.
  Withdrawal (`withdrawn_at`, or `status` `withdrawn`/`revoked`) wins over everything; then
  `status: expired` or an `expires_at` at/before now is `expired`; `granted: false` is `invalid`;
  `granted: true` or `status: granted` is `active`; anything else is `missing`. A non-object
  record is `invalid`. An unreadable `expires_at` is `invalid`, never `active`.
- The legacy `{"granted": true}` record stays active for every purpose. When `scopes` is
  present, a purpose must be listed to use the record; the purposes in use are `labels` and
  `pensieve`.
- Withdrawal makes a record inactive everywhere. It is also a deletion request for derived
  biometric samples (see below), not only a flag.
- Both exports gate on consent. Label export refuses (`409`) when any confirmed person is not
  active for `labels`, naming every offender and writing nothing. The Pensieve export skips a
  person who is not active for `pensieve` and reports each state in its warnings and README.
  The Pensieve seed contains only `person`, `seat` and `mic` rows; voiceprints and faceprints
  never leave Dossier.
- Exported label consent is minimal and stable: `{"granted": <bool>, "status": <state>}`,
  plus `"scopes": [<sorted strings>]` only when the stored record had a `scopes` key.
- Export manifests carry no consent record at all: only person ids, a roster digest and
  booleans such as "has a voiceprint". Consent evidence, dates and scopes stay in the database.

## Biometrics

Voiceprints and faceprints are biometric templates:

- `voiceprint.embedding` is `vector(192)`; `faceprint.embedding` is `vector(512)`.
- They are stored only in the private Postgres volume and are never committed, exported, or served
  as raw media. `face_track` embeddings come from the bundled SFace backend by default
  (Apache-2.0); ArcFace remains optional and non-commercial.
- `DELETE /api/people/{id}` deletes every voiceprint, faceprint, match and seat/mic row for
  that person, cascading from `person`.
- Matching never guesses. A name is accepted only when `score >= match_floor` **and**
  `margin >= match_margin`; otherwise the cluster stays unknown until a human maps it.
- `person_match.confirmed` is the boundary between a model guess and ground truth. Exports include
  only confirmed rows.
- Export manifests describe identity without exposing templates: cluster and person ids, a face
  track id, "has a voiceprint" booleans and SHA-256 digests. Embedding vectors and face geometry
  never appear in a manifest.

## Masters and derived artifacts

- Masters, labels, analysis output and model weights live in the single external S3 bucket
  (the `datasets`, `models`, `runs`, `exports` and resources prefixes); the database and the
  persisted operator settings live in the `pgdata` and `config` volumes. Bucket objects and
  both volumes are gitignored by construction and never part of an image or a release artifact.
  Back up `pgdata`, the `config` volume and the bucket together, consistently.
- The release terms of the podcast masters govern the dataset. Do not publish them.
- A **reference** episode points at masters on a read-only SMB/S3 media root, which is an
  import source and archive only: Dossier never writes the source. The conversion tool
  (`tools/import_reference_masters.py`) copies each master into the bucket under the episode
  workspace prefix, verifies HEAD size and SHA-256, and flips the row to managed - after
  conversion the bucket copy is authoritative and the media-root original is no longer read.
  New episodes created from a media root in object-store mode are imported the same way at
  creation. Deleting an episode removes its database rows and workspace, and its bucketed
  masters then become GC-eligible under the datasets orphan sweep (see `docs/storage.md`).
  Until conversion runs, an unconverted reference master exists only on its root: root
  browsing in the UI still works, but playback and job paths resolve the missing bucket
  master and fail visibly — conversion (via the tool above or a re-ingest) is required
  before the episode works again. The speaker audio cache under `analysis/audio/` is
  derived data.
- `app/ui/` is a build artifact and is gitignored. `web/dist/` is a build artifact.

## Retention

- `DOSSIER_EXPORTS_RETENTION_DAYS` sets the export retention window (default 30 days;
  `0` keeps every export). There is no general retention knob for other data.
- A `gc` command (M2+) removes stale `analysis/` output and old runs. It never deletes labels
  without explicit confirmation.
- The `gc_resources`/`gc_exports` sweeps apply the same retention windows in object-store
  mode (listing-based, fail-closed on any unreadable reference); see `docs/storage.md`.
- Deleting a person deletes biometric samples immediately, independent of the retention window.
- Deleting an episode cascades to its sources, tracks, turns, matches and labels; derived files in
  the episode directory are removed separately by the media layer.

## Encryption and access

- Encryption at rest for `pgdata`, the `config` volume, the bucket and backups is the
  operator's responsibility. Use full-disk/volume encryption or an encrypted filesystem;
  Dossier does not implement application level encryption.
- Run behind localhost or a VPN for v1. There is no multi-tenant isolation. If the API is exposed
  beyond that boundary, add authentication before exposure (copy Plogger's Argon2 + server-side
  sessions + CSRF; do not invent a second scheme).
- Only the `api` container publishes a port (loopback-bound by default; it
  also serves the browser editor at `/editor/`). Postgres and Valkey stay
  on the internal network.
- The pinned third-party editor JavaScript now runs same-origin with full
  Dossier origin reach, unlike the former credential-less confined container.
  That exposure is bounded by the localhost/no-auth model above and the sha256
  pin on the editor build, and the iframe is deliberately unsandboxed because
  the bridge needs DOM and `postMessage` access to it.
- The `migrate` service uses a DDL-capable role. `api` and both workers use a runtime role with no
  `CREATE`/`ALTER` rights. Keep `DOSSIER_MIGRATION_DATABASE_URL` out of the API environment.
- Take a `pg_dump` before applying a migration to a non-empty database. Store backups with the same
  access controls as the database.

## Logs and diagnostics

- Job logs live under the episode/run directories, not in the database. They must not contain
  embeddings, raw audio, or full filesystem paths beyond the data roots.
- `/health` and `/readyz` are unauthenticated but expose only liveness/readiness state.
- Do not attach masters or biometric samples to bug reports. A reproduction should use synthetic
  fixtures.

## Licences

- 3D-Speaker and Light-ASD are friendly licences; keep their notices in `training/*/vendor/`.
- The licences recorded for the components Dossier uses:
  - Light-ASD (active speaker detection): MIT.
  - 3D-Speaker (speaker embeddings, ERes2Net): Apache-2.0.
  - YuNet face detection (OpenCV Zoo): MIT.
  - SFace face recognition (OpenCV Zoo): Apache-2.0.
  - sherpa-onnx (segmentation and embedding runtime): Apache-2.0.
  - ffmpeg (media decode): LGPL by default; builds with GPL components are GPL. Dossier
    invokes ffmpeg but does not redistribute it.
- The Pensieve handoff includes `THIRD_PARTY_NOTICES.md` with exactly this list. It makes no
  new claims; update this section first if an upstream licence changes.
- InsightFace pretrained models are **non-commercial**. Do not ship them in a commercial build.
  SFace is the default face-identity backend; enable ArcFace only if the licence is acceptable
  for the deployment.
- The dataset's own release terms override everything above.

## Operator checklist

1. Record consent before enrolling a person.
2. Keep secret files (`secrets/postgres_password`, the config-volume S3 key files), dumps and
   volumes out of git and off shared drives. There is no env file to protect — do not create one;
   secrets are never committed and never printed.
3. Verify volume encryption and backup restoration at least once per deployment.
4. Review `DOSSIER_EXPORTS_RETENTION_DAYS` and run the `gc_exports`/`gc_resources` jobs on a schedule.
5. Before any migration: dump, then migrate, then run schema checks.
6. Before any export: confirm consent and that no biometric rows are included.
