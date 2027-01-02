# Status

All milestones are implemented end to end:

- **Scaffold and infrastructure** - Compose topology, Docker images, pgvector/Postgres 19,
  Valkey/arq, `/health` and `/readyz`, security headers, SPA mount and CI-style checks.
- **Data foundation** - 22 typed ORM models (22 tables), repositories, UnitOfWork, services,
  registries, Alembic revisions (including biometric FK indexes and null-safe job idempotency).
- **Ingest and playback** - bundle discovery, ffprobe, hashing, dedupe, dataset storage, range
  media streaming, multi-track speaker detection, and show/episode pages. Uploaded masters
  are PUT into the bucket at creation.
- **Detection** - YuNet face tracks and thumbnails, per-mic VAD + sherpa diarization,
  ERes2Net voiceprints, Light-ASD scoring, GPU locks, jobs, `/ws/jobs`, and the episode timeline.
- **Speech recognition** - the `transcribe` task produces `analysis/transcript.json` and
  `analysis/captions.srt` (faster-whisper default, Hebrew snapshot for Hebrew shows, sherpa
  fallback; see [models.md](models.md#speech-recognition)).
- **Mapping and labels** - cluster <-> person <-> face-track mapping, confirmation, voiceprint
  enrollment, and confirmed-only RTTM/JSON label export. The review page supports inline person
  creation and cluster merges.
- **Evaluation and training** - DER, ID precision/recall/F1, ASD F1/mAP, a train-profile worker,
  vendored Light-ASD and 3D-Speaker recipes, voice threshold calibration, and a metrics page.
- **Editor (FilmCraft)** - browser editor served by the API at `/editor/` on the same origin
  as the SPA, plus a `filmcraft` CLI worker for build jobs on the `edit` queue (see
  [infra.md](infra.md#filmcraft-editor-served-by-the-api)).
- **Roster export bundle** - Dossier-owned manifest-first bundle (`manifest.json`, `roster.json`, `thresholds.json`, weights, README, notices); only roster mapping data leaves Dossier, no biometrics.

The automated acceptance suite runs without GPUs or model downloads, with fakes and
synthetic media. Real model paths (YuNet/sherpa/ERes2Net) and a full Compose smoke were also
exercised locally; fine-tuning itself requires the show's dataset, the train image and a GPU.

Read [architecture.md](architecture.md), [infra.md](infra.md),
[storage.md](storage.md), and [data-governance.md](data-governance.md) before
extending the data layer.
