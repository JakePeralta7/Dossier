# Dossier

The workshop where a show's roster is built: ingest the masters, detect the faces and voices, let
a human map them, measure the result, and only then fine-tune.

Dossier is a self-hosted FastAPI + Postgres/pgvector + Valkey service with a React SPA built into
the API image. It produces a seeded roster, calibrated thresholds, and ONNX weights for
[roster export bundle](https://github.com/JakePeralta7/roster export bundle). It also serves the FilmCraft browser
editor at `/editor/` and runs FilmCraft CLI build jobs; see
[infra.md](docs/infra.md#filmcraft-editor-served-by-the-api).

## Quickstart

> **Warning - LAN-direct bind, no per-user authentication by default.** The `api` port
> defaults to a LAN-direct bind (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1): any device that can
> reach the host on the LAN (or VPN) can reach the app, and Dossier has no per-user
> authentication unless you enable the optional OIDC gate (off by default; see
> [authentication.md](docs/authentication.md)). Treat the LAN as the trust boundary and do
> not port-forward this bind. To publish on the host's loopback only instead, set
> `API_BIND_HOST=127.0.0.1` before bringing the stack up:
>
> ```bash
> API_BIND_HOST=127.0.0.1 docker compose up -d   # PowerShell: $env:API_BIND_HOST='127.0.0.1'
> ```
>
> See [infra.md (Published bind)](docs/infra.md#published-bind-dd1).

There is no env file. Create the Postgres password secret and a settings encryption key,
bring the stack up, and complete the first-run `/setup` page:

```bash
mkdir -p secrets
printf '%s' 'devpassword' > secrets/postgres_password   # any strong value; keep mode 600
chmod 600 secrets/postgres_password
export DOSSIER_SETTINGS_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
git submodule update --init --recursive
docker compose -f compose.yaml -f compose.override.yaml up --build
# PowerShell: $env:DOSSIER_SETTINGS_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
```

`compose.yaml` holds the production-shaped runtime stack; `compose.override.yaml` is the
local-dev overlay (auto-loaded by plain `docker compose`, or pass it explicitly as above).
Production commands use the base file explicitly, e.g.
`docker compose -f compose.yaml up -d --build`, so the local-dev override is excluded.
Optional overlays: `compose.test.yaml` (host tests: publish Postgres and create
`dossier_test`) and `compose.storage.yaml` (bind volumes under `DOSSIER_DATA_HOST`).

`DOSSIER_SETTINGS_KEY` (>= 32 characters) encrypts UI-managed secrets at rest in
PostgreSQL. Keep it with your database backup: losing it makes stored S3/OIDC secrets
unreadable, and rotating it means re-entering them in Settings.

Open <http://localhost:8000> (redirects to `/setup` until setup completes) and retrieve the
per-boot setup token from the API logs (minted in memory and logged once):

```bash
docker compose logs api   # find the setup_token=<token> line from this boot
```

Enter the token plus your S3 endpoint/bucket/region/addressing and access keys; values are
stored in PostgreSQL and never committed. `postgres` reads `secrets/postgres_password`
(gitignored) on first init; changing it later does not change an initialized database
password (use `ALTER ROLE`).

- UI: <http://localhost:8000/ui/>
- Health: <http://localhost:8000/health> (always 200)
- Readiness: <http://localhost:8000/readyz> (503 until setup completes and S3 is configured)

Configuration has two classes:

- **Bootstrap (env-only):** Postgres DSN/password file, Valkey URL,
  `DOSSIER_SETTINGS_KEY`, DB pool knobs, per-worker queue/concurrency and the editor
  capability secret. See [infra.md](docs/infra.md#configuration).
- **Runtime settings (UI-owned):** S3, OIDC, matching thresholds, ASR/backends, model/data
  paths, limits, retention, queue tuning, cookie security and trusted hosts; persisted in
  PostgreSQL and edited at `/settings` or `/api/settings`. See
  [storage.md](docs/storage.md#runtime-settings-in-postgresql).
  The Settings page is registry-driven (sections -> groups -> fields with stable anchors,
  accessible disclosures, whole-page Save/Discard, draft keep/replace/clear secret
  semantics, and unsaved-draft navigation guard).

To keep Docker's volumes on another drive:

```bash
DOSSIER_DATA_HOST=<host-data-dir> \
docker compose -f compose.yaml -f compose.override.yaml -f compose.storage.yaml up -d --build
```

Episodes are uploaded as files; masters are PUT into the bucket on ingest, while analysis
and labels live in the bucket workspace. See [storage.md](docs/storage.md).

## Artifact map

| Path | Purpose |
|---|---|
| `app/` | Deployable FastAPI app, domain layers, workers, model assets |
| `alembic/`, `alembic.ini` | Synchronous Alembic environment and revisions (DDL role) |
| `web/` | React 19 + Vite SPA; `web/icons` is a pinned submodule; `web/codegen` is an npm workspace |
| `training/` | Separate PyTorch/pip environment; never imported by `app/` |
| `clients/python/` | Independent `dossier-client` uv project (own lockfile and CI job) |
| `mcp/dossier-mcp/` | Independent stdio `dossier-mcp` uv project over `dossier-client` |
| `docker/` | Shared-context images: `docker/<service>.Dockerfile` + matching `docker/<service>.Dockerfile.dockerignore` read by BuildKit |
| `compose.yaml`, `compose.override.yaml`, `compose.test.yaml`, `compose.storage.yaml` | Stack entrypoint and purpose overlays |
| `contracts/` | Canonical committed API contract (`contracts/openapi-v1.json`) and notes |
| `tools/` | CI-wired generators and developer utilities |
| `tests/`, `docs/` | Postgres-backed root tests and topic docs |

## Documentation

**New here?** Start with [docs/README.md](docs/README.md); the main topics are
[architecture.md](docs/architecture.md), [infra.md](docs/infra.md),
[authentication.md](docs/authentication.md), [storage.md](docs/storage.md),
[models.md](docs/models.md), [review.md](docs/review.md),
[data-governance.md](docs/data-governance.md) and [status.md](docs/status.md).
The public API contract is [contracts/openapi-v1.json](contracts/openapi-v1.json);
see [contracts/README.md](contracts/README.md).

## Develop and verify

```bash
uv sync --extra dev
uv run python -m app                                  # or: uvicorn app.main:app --reload
cd web && pnpm install --frozen-lockfile && pnpm run build && pnpm run dev
```

Tests always run against Postgres (never SQLite). The single source of truth for local
checks and the CI mirrors is [AGENTS.md](AGENTS.md#commands); the disposable test-database
route lives there too. Subproject-specific commands live in the nearest `AGENTS.md`
(`web/AGENTS.md`, `training/AGENTS.md`, `clients/python/AGENTS.md`,
`mcp/dossier-mcp/AGENTS.md`).

## License

MIT. Third-party notices are collected in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md);
model licences (including per-model verified/unverified status) are audited in
[models.md](docs/models.md#license-audit), and data rules in
[data-governance.md](docs/data-governance.md).
