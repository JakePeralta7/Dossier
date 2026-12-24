# AGENTS.md

Guidance for AI agents working on the Dossier training package (`training/`).
The nearest `AGENTS.md` governs; repo-wide conventions live in `../AGENTS.md`.

## Separate toolchain

`training/` is a separate pip project (`training/pyproject.toml`, Python
`>=3.11`, no uv workspace membership) served by the profile-gated `train`
Compose service (`docker compose -f compose.yaml --profile train up train` for
runtime targets; add `-f compose.override.yaml` for the local-dev target). It must never be
imported by `app/`; only the training worker, CLI and tests import
`dossier_training`. The train image (`docker/train.Dockerfile`) is based on
`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` and supplies `torch`/`torchaudio`;
those are deliberately not pinned in `training/pyproject.toml`. Dependabot
tracks `training/` as its own pip entry.

## Commands

From the repo root:

- Lint: `uv run ruff check training`
- Format: `uv run ruff format training` (CI checks the repo list excluding
  training; keep training formatted).
- Typecheck: `uv run mypy training/dossier_training`
- Tests: `uv run pytest -q tests/test_asd_training.py tests/test_voice_training.py`
  (actually the training tests live under the repo `tests/`; root
  `tests/conftest.py` adds `training/` to `sys.path`, and the package is not
  installed into the app environment). The full Postgres-backed suite is
  `uv run pytest -q` from the repo root as documented in `../AGENTS.md`.

Evaluation CLI (no torch required for the eval core):

```bash
PYTHONPATH=training python -m dossier_training.run eval --help
PYTHONPATH=training python -m dossier_training.run train-asd --help
PYTHONPATH=training python -m dossier_training.run train-voice --help
PYTHONPATH=training python -m dossier_training.run export-voice --help
PYTHONPATH=training python -m dossier_training.run calibrate --help
```

Worker entrypoint: `python -m dossier_training.worker` (arq, `train` queue),
started by the `train` Compose profile.

## Layout

- `dossier_training/run.py` - CLI dispatch (`eval`, `train-asd`,
  `export-asd`, `train-voice`, `export-voice`, `export-ecapa`, `calibrate`).
- `dossier_training/eval/` - DER, identification, ASD metrics and reports.
- `dossier_training/asd/` - ASD dataset, training, export and vendored Light-ASD
  (`asd/vendor/light_asd/` with MIT `LICENSE`/`NOTICE.md`).
- `dossier_training/voice/` - voice dataset, ECAPA/ERes2Net training, export,
  calibration and vendored 3D-Speaker (`voice/vendor/3d_speaker/` with
  Apache-2.0 `LICENSE`/`NOTICE.md`).
- `dossier_training/worker.py`, `defaults.py`, `storage.py`, `lineage.py`,
  `json_logging.py` - train queue worker and shared plumbing.
- `asd/` and `voice/` at the top of `training/` are short pointer READMEs;
  long-form training docs live in [docs/training.md](../docs/training.md) and
  the package-local index is [training/README.md](README.md).

## Conventions

- Never import `app` from `training/`; keep the training storage client and
  database access independent.
- Preserve vendored licences/notices (`vendor/.../LICENSE`, `NOTICE.md`) and
  note new third-party assets in `../THIRD_PARTY_NOTICES.md` and
  `../docs/models.md`.
- Keep training code typed (`mypy training/dossier_training`), avoid editing
  applied revisions, and keep data paths inside the documented S3 workspace
  layout (`../docs/storage.md`, `../docs/data-governance.md`).
