# Development environment notes

Agent-facing conventions live in the root [AGENTS.md](../AGENTS.md); commands
and verification gates live in [AGENTS.md#verification](../AGENTS.md#verification).
This page records environment exceptions and toolchain deviations that would
otherwise bloat the always-loaded root instructions.

## Deliberate exceptions

- `web/icons` is a pinned git submodule (not a published package).
- `third_party/onnxruntime-shim/` is a tracked local path source referenced by
  `[tool.uv.sources]` in `pyproject.toml`; other `third_party/` content is
  runtime-only and ignored (`secrets/` keeps only `.gitkeep`; `exports/`,
  `datasets/`, `runs/`, `models/` are gitignored).
- Toolchain deviations from the hub baseline: Python `3.14` (not `3.15`);
  Node `24` (not `26`); `pgvector/pgvector:1.0.0-pg19` (Postgres 19 + pgvector,
  not `18.x`); uv image `0.13` (not `0.13.7`); `training/` uses Python `>=3.11`,
  pip and `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` with its own
  Dependabot entry; `web/codegen` is an npm workspace pinned to TypeScript
  `5.9.3` / `openapi-typescript` `7.13.0` while `web/` uses pnpm `12.21.0` and
  TypeScript `^7.0.2`. Ecosystem baseline lives in hub
  `docs/toolchain-baseline.md`; Dependabot config is
  `.github/dependabot.yml` (no local `docs/toolchain.md` and no Renovate).

## Local verification notes

- Tests always run against Postgres, never SQLite. The disposable host test
  database uses `-p dossier-test`: `compose.yaml` pins `name: dossier`, so `-p`
  gives a throwaway project with its own project-scoped pgdata volume on a
  distinct host port, creating `dossier_test` on a fresh volume.
- `docs/infra.md` points at the [AGENTS.md Verification
  section](../AGENTS.md#verification) as the single source of truth for local
  commands; do not keep a second command list here.
