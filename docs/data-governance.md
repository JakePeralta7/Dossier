# Data governance

Dossier processes **biometric data** (voices and faces) and podcast masters that may not be public.
This document states the rules the software enforces and the rules the operator must enforce.

## Consent

- `person.consent` is a JSONB record of what each person agreed to: recording, model training,
  export, and any expiry. It is part of the roster, not an afterthought.
- M4 label exports (`labels/turns.rttm`, `people.json`, `faces.json`) include the consent object
  verbatim but do not block on it: a confirmed mapping is already a human decision. The M8 Pensieve
  export is the gate that refuses a person whose consent is not granted (`granted is true` or
  `status == "granted"`).
- An export refuses a person without recorded consent. The seed exported to Pensieve contains only
  `person`, `seat` and `mic` rows; voiceprints and faceprints never leave Dossier.
- Consent can be withdrawn. Withdrawal is a deletion request for derived biometric samples (see
  below), not only a flag.

## Biometrics

Voiceprints and faceprints are biometric templates:

- `voiceprint.embedding` is `vector(192)`; `faceprint.embedding` is `vector(512)`.
- They are stored only in the private Postgres volume and are never committed, exported, or served
  as raw media. `face_track` embeddings are optional and gated by the ArcFace licence decision.
- `DELETE /api/people/{id}` deletes every voiceprint, faceprint, match and seat/mic row for
  that person, cascading from `person`.
- Matching never guesses. A name is accepted only when `score >= match_floor` **and**
  `margin >= match_margin`; otherwise the cluster stays unknown until a human maps it.
- `person_match.confirmed` is the boundary between a model guess and ground truth. Exports include
  only confirmed rows.

## Masters and derived artifacts

- Masters, labels, analysis output and model weights live in the `datasets`, `models`, `runs` and
  `exports` volumes. They are gitignored and never part of an image or a release artifact.
- The release terms of the podcast masters govern the dataset. Do not publish them.
- A **reference** episode points at masters on a read-only SMB/S3 media root. Dossier copies
  nothing there, never writes the source, and deleting the episode removes only its local
  workspace and database rows. The speaker audio cache under `analysis/audio/` is derived data.
- `app/ui/` is a build artifact and is gitignored. `web/dist/` is a build artifact.

## Retention

- `DOSSIER_RETENTION_DAYS` sets the retention window (default 365 days).
- A `gc` command (M2+) removes stale `analysis/` output and old runs. It never deletes labels
  without explicit confirmation.
- Deleting a person deletes biometric samples immediately, independent of the retention window.
- Deleting an episode cascades to its sources, tracks, turns, matches and labels; derived files in
  the episode directory are removed separately by the media layer.

## Encryption and access

- Encryption at rest for `pgdata`, `datasets` and backups is the operator's responsibility. Use
  full-disk/volume encryption or an encrypted filesystem; Dossier does not implement application
  level encryption.
- Run behind localhost or a VPN for v1. There is no multi-tenant isolation. If the API is exposed
  beyond that boundary, add authentication before exposure (copy Plogger's Argon2 + server-side
  sessions + CSRF; do not invent a second scheme).
- Only the `api` container publishes a port. Postgres and Valkey stay on the internal network.
- The `migrate` service uses a DDL-capable role. `api` and both workers use a runtime role with no
  `CREATE`/`ALTER` rights. Keep `DOSSIER_MIGRATION_DATABASE_URL` out of the API environment.
- Take a `pg_dump` before applying a migration to a non-empty database. Store backups with the same
  access controls as the database.

## Logs and diagnostics

- Job logs live under the episode/run directories, not in the database. They must not contain
  embeddings, raw audio, or full filesystem paths beyond the data roots.
- `/health` and `/ready` are unauthenticated but expose only liveness/readiness state.
- Do not attach masters or biometric samples to bug reports. A reproduction should use synthetic
  fixtures.

## Licences

- 3D-Speaker and Light-ASD are friendly licences; keep their notices in `training/*/vendor/`.
- InsightFace pretrained models are **non-commercial**. Do not ship them in a commercial build.
  Enable ArcFace only if the licence is acceptable for the deployment.
- The dataset's own release terms override everything above.

## Operator checklist

1. Record consent before enrolling a person.
2. Keep `.env`, `.env.migrate`, dumps and volumes out of git and off shared drives.
3. Verify volume encryption and backup restoration at least once per deployment.
4. Review `retention_days` and run `gc` on a schedule.
5. Before any migration: dump, then migrate, then run schema checks.
6. Before any export: confirm consent and that no biometric rows are included.
