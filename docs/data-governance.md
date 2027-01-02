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
  `roster_export`.
- Withdrawal makes a record inactive everywhere. It is also a deletion request for derived
  biometric samples (see below), not only a flag.
- Both exports gate on consent. Label export refuses (`409`) when any confirmed person is not
  active for `labels`, naming every offender and writing nothing. The roster export bundle export skips a
  person who is not active for `roster_export` and reports each state in its warnings and README.
  The roster export bundle seed contains only `person`, `seat` and `mic` rows; voiceprints and faceprints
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
  (the `datasets`, `models`, `runs`, `exports` and resources prefixes); the database, runtime
  settings and encrypted secrets live in the `pgdata` volume, while `config` holds only
  legacy archives and the OIDC state-cookie key. Bucket objects and both volumes are
  gitignored by construction and never part of an image or a release artifact.
  Back up `pgdata`, the `config` volume, the bucket and `DOSSIER_SETTINGS_KEY` together,
  consistently.
- The release terms of the podcast masters govern the dataset. Do not publish them.
- Episodes are created only by uploading files; Dossier PUTs each master into
  the bucket under the episode workspace prefix at ingest, and the bucket copy
  is authoritative. Deleting an episode removes its database rows and workspace,
  and its bucketed masters then become GC-eligible under the datasets orphan
  sweep (see `docs/storage.md`). The speaker audio cache under `analysis/audio/`
  is derived data.
- `app/ui/` is a build artifact and is gitignored. `web/dist/` is a build artifact.

## Retention

- The export retention setting (Settings > Limits & retention, default 30 days;
  `0` keeps every export) sets the export retention window. There is no general
  retention knob for other data.
- A `gc` command (M2+) removes stale `analysis/` output and old runs. It never deletes labels
  without explicit confirmation.
- The `gc_resources`/`gc_exports` sweeps apply the same retention windows in object-store
  mode (listing-based, fail-closed on any unreadable reference); see `docs/storage.md`.
- Deleting a person deletes biometric samples immediately, independent of the retention window.
- Deleting an episode cascades to its sources, tracks, turns, matches and labels; derived files in
  the episode directory are removed separately by the media layer.

## Encryption and access

- Encryption at rest for `pgdata`, the `config` volume, the bucket and backups is the
  operator's responsibility. Use full-disk/volume encryption or an encrypted filesystem.
  Runtime secrets (S3 keys, OIDC client secret) are additionally encrypted at rest in
  PostgreSQL with `DOSSIER_SETTINGS_KEY`; other data has no application-level encryption.
- The `api` port defaults to a **LAN-direct bind**
  (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1): any device that can reach the host on the LAN
  (or VPN) can reach the app. Treat the LAN as the trust boundary; do not port-forward
  this bind. Per-user authentication is the optional OIDC gate, **disabled by default**
  (enable it before exposing the API beyond a trusted LAN; see `docs/infra.md`,
  Authentication (optional OIDC)). There are no per-user roles and no multi-tenant
  isolation yet, and no local password accounts. Set `API_BIND_HOST=127.0.0.1` for the
  loopback hardening profile (publish on the host's loopback only); see `docs/infra.md`
  (Published bind (DD1)).
- Only the `api` container publishes a port (LAN-direct by default as above; it
  also serves the browser editor at `/editor/`). Postgres and Valkey stay
  on the internal network.
- API tokens (OIDC enabled) are stored as SHA-256 digests in `auth_tokens` with
  owner, name, scopes, expiry and last-used metadata; the plaintext is never
  persisted. A read token can read all show data, including media and biometric
  metadata, because there is no per-user data isolation. Token hashes are
  included in `pgdata` backups; revoke a token if a backup leaks.
- The pinned third-party editor JavaScript now runs same-origin with full
  Dossier origin reach, unlike the former credential-less confined container.
  That exposure is bounded by the access model above (OIDC gate when enabled,
  otherwise the trusted-LAN/no-auth default) and the sha256 pin on the editor
  build, and the iframe is deliberately unsandboxed because the bridge needs
  DOM and `postMessage` access to it.
- The `migrate` service uses a DDL-capable role. `api` and both workers use a runtime role with no
  `CREATE`/`ALTER` rights. Keep `DOSSIER_MIGRATION_DATABASE_URL` out of the API environment.
- Take a `pg_dump` before applying a migration to a non-empty database. Store backups with the same
  access controls as the database.

## Logs and diagnostics

- Job logs live under the episode/run directories, not in the database. They must not contain
  embeddings, raw audio, or full filesystem paths beyond the data roots.
- `/health` and `/readyz` are unauthenticated but expose only liveness/readiness state.
  When OIDC auth is enabled, the session/login/callback auth routes and `/api/setup/*`
  are also public by design; they expose only auth state/redirects and (pre-setup, gated
  by loopback + token) setup status. Auth logs never include client secrets, tokens or
  authorization codes.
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
    invokes the distribution ffmpeg binary only in the train and FilmCraft images
    (the training loaders shell out to it and `filmcraft-cli` spawns it internally;
    the API/worker decode paths use PyAV's bundled FFmpeg libraries in-process) and
    does not redistribute that binary.
- `THIRD_PARTY_NOTICES.md` (repo root) collects the third-party notices for the
  components Dossier ships or fetches and is included in the roster export bundle; it
  makes no new claims beyond this section and the per-model audit in
  [docs/models.md](models.md#license-audit) (verified / inferred / unverified status
  per model). Update this section first if an upstream licence changes.
- InsightFace pretrained models are **non-commercial**. Do not ship them in a commercial build.
  SFace is the default face-identity backend; enable ArcFace only if the licence is acceptable
  for the deployment.
- The dataset's own release terms override everything above.

## Operator checklist

1. Record consent before enrolling a person.
2. Keep secrets (`secrets/postgres_password`, `DOSSIER_SETTINGS_KEY`), dumps and volumes out of
   git and off shared drives. There is no env file to protect — do not create one; secrets are
   never committed and never printed.
3. Verify volume encryption and backup restoration at least once per deployment.
4. Review export/resource retention in Settings and run the `gc_exports`/`gc_resources` jobs on a schedule.
5. Before any migration: dump, then migrate, then run schema checks.
6. Before any export: confirm consent and that no biometric rows are included.
