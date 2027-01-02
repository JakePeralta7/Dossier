# AGENTS.md

Guidance for AI agents working on `dossier-mcp` (`mcp/dossier-mcp`).

## This is an independent uv project

`mcp/dossier-mcp` has its own `pyproject.toml`, `uv.lock` and `.venv`, exactly
like `clients/python`. It is **not** a uv workspace member: do not add
`[tool.uv.workspace]` anywhere, and run uv commands from this directory.
`dossier-client` is a real dependency pinned to `0.1.0` with a monorepo path
source (`../../clients/python` in `[tool.uv.sources]`); after the PyPI release
the source override can be dropped.

## Commands

- Install: `uv sync --group dev` (Python >= 3.14).
- Lock: `uv lock` (commit `uv.lock`).
- Lint/format: `uv run ruff check .` and `uv run ruff format --check .`.
- Types: `uv run mypy src`.
- Tests: `uv run pytest -q` (no network, no real sleeps, no live server).
- Build: `uv build` (sdist + wheel; `dist/` is ignored).
- Golden files: `uv run python tests/test_golden_parity.py` (only after an
  intentional tool-surface or error-code change).
- Integration (opt-in): `DOSSIER_INTEGRATION=1` plus `DOSSIER_URL`, then
  `uv run pytest -q -m integration`.
- Run: `uv run python -m dossier_mcp` with `DOSSIER_URL` (and
  `DOSSIER_API_TOKEN` for writes). Logs go to stderr; stdout is MCP stdio only.
- Image (from the repo root; the context must include `clients/python`):
  `docker build -f docker/dossier-mcp.Dockerfile -t dossier-mcp:dev .`

## Layout

- `src/dossier_mcp/runtime.py` - the single `MCPServer`, the injected
  `DossierMcpClient`, the correlation-id `ContextVar`, the tool annotations,
  `DossierMcpError`, `require_confirm`, `ensure_writes_allowed`, `register_tool`
  (name and annotations always come from the operation table), redaction and
  the `dossier_errors` decorator. It imports no helpers, so there is no cycle.
- `src/dossier_mcp/operations.py` - the operation table derived from
  `dossier_client.default_registry()`: filter to `mcp_exposed`, then the
  fail-closed exclusion policy (token-forbidden families, editor capability,
  media/file/thumb/captions/settings/setup/auth segments, non-JSON response
  kinds). There is exactly one route source; no helper builds an HTTP request.
- `src/dossier_mcp/client.py` - the only place that talks HTTP: one
  `dossier_client.DossierClient` restricted to the MCP registry, plus the
  read-only gate, coded error mapping and operation-table check.
- `src/dossier_mcp/plugins.py` - `ReadOnlyGuard`, the MCP's client-seam guard
  (dossier-client installs its own protected guard too).
- `src/dossier_mcp/settings.py` - environment-only settings: `DOSSIER_URL`,
  `DOSSIER_API_TOKEN` (`SecretStr`, `repr=False`), `DOSSIER_TIMEOUT`
  (default 30, max 120), `DOSSIER_READ_ONLY` (default true),
  `DOSSIER_MAX_ROWS` (default 100), and explicit network opt-ins
  `DOSSIER_ALLOW_INSECURE_HTTP` / `DOSSIER_ALLOW_PRIVATE_NETWORK` (default
  false). No database environment, never `import app`.
- `src/dossier_mcp/results.py` - `ListResult`, `ArrayResult`, `DeletedResult`,
  `SuccessResult` TypedDicts and JSON conversion.
- `src/dossier_mcp/schema.py` - shared `Annotated` aliases (`ShowId`,
  `EpisodeId`, `ClusterKey`, `Limit`, `Offset`, `Confirm`, ...).
- `src/dossier_mcp/helpers/` - one module per domain plus `_shared.py`
  (`paged`, `one`, `array`, `write`, `deleted`, `success`). Every helper passes
  an operation id from the table to `client.execute`.
- Read tools register at import (`runtime.register_tool`); write tools register
  only through `helpers.register_writes()`, called by `server.register_helpers`
  after settings load and only when `DOSSIER_READ_ONLY=false`. **Never** call
  write registration at module import time.

## Tool conventions

- A tool's name is its operation id and its annotation is derived from the
  registry: `READ_ONLY` for safe methods, `WRITE_DESTRUCTIVE` when the client
  marks the operation destructive, otherwise `WRITE_SAFE`.
- Destructive tools take `confirm: Confirm = False` and call
  `runtime.require_confirm(confirm, "<tool>")` before touching the client.
- Request bodies are the generated `dossier_client` wire models; do not hand
  copy their fields.
- Tool docstrings are one line; parameter descriptions come from
  `schema.py`.
- Never log API tokens or request bodies. `_safe_args` redacts by parameter
  name; add sensitive names to `_SENSITIVE_KEY` if you introduce one.

## Error handling

- Decorate every tool function with `@runtime.dossier_errors` so failures
  become coded `ToolError`s. Confirmation errors raised inside the tool are
  already `DossierMcpError`s and pass through unchanged.
- Raise `runtime.DossierMcpError(code, message)` for anticipated failures.
  Codes: `INVALID_INPUT`, `AUTH_FAILED`, `FORBIDDEN`, `NOT_FOUND`, `CONFLICT`,
  `PAYLOAD_TOO_LARGE`, `UNSUPPORTED_MEDIA_TYPE`, `RANGE_NOT_SATISFIABLE`,
  `PRECONDITION_REQUIRED`, `RATE_LIMITED`, `SERVER_ERROR`, `UPSTREAM_ERROR`,
  `HTTP_ERROR`, `READ_ONLY`, `CONFIRMATION_REQUIRED`, `CONFIG_ERROR`,
  `INTERNAL_ERROR`. The status table lives in `runtime.STATUS_CODES`.
- The decorator sets and resets the correlation id, logs safe arguments and
  redacts credentials from messages.

## Exclusions (never expose)

Editor capability routes (`/episodes/{id}/edit...`), binary media,
thumbnails, captions/text exports, resource files and downloads, multipart or
octet-stream uploads, settings/configuration, setup, OIDC/login/logout, token
management, credential tests and WebSocket tickets. The public contract already
excludes them; `operations.py` re-checks and refuses to start on a violation,
and `tests/test_exclusions.py` pins plain and encoded forms.

## Config / env conventions

`.env.example` is the canonical list. `load_settings(env)` accepts a mapping so
tests do not monkeypatch `os.environ`. Writes require both
`DOSSIER_READ_ONLY=false` and `DOSSIER_API_TOKEN`; the token's scope cannot be
inspected by the MCP, so a read-scope token fails at call time with
`FORBIDDEN` (the server is the authorization boundary).

## Testing rules

- No network calls in unit tests. `tests/fakes.py` provides `FakeClient`,
  `Call` and `make_result`; `tests/conftest.py` restores the runtime globals
  after every test.
- Read-only registration is asserted in fresh subprocesses
  (`tests/test_read_only.py`) because tool registration is global and
  irreversible.
- `tests/test_golden_parity.py` pins the whole tool surface
  (`tests/golden/tools.json`: input/output schema, annotations, description)
  and the error-code mapping (`tests/golden/error_codes.json`). Both files are
  deterministic (sorted keys, no timestamps) and regenerate only after an
  intentional change.
- `tests/test_integration.py` is marked `integration` and skipped with an
  explicit reason unless `DOSSIER_INTEGRATION=1`; it discovers rows through
  the API and never hardcodes UUIDs.
- Docker is not required for the suite: `tests/test_dockerfile.py`,
  `tests/test_release_workflow.py` and `tests/test_ci_parity.py` check the
  Dockerfile, the GHCR workflow, CI and Dependabot statically.

## Add a new tool (recipe)

1. Confirm the operation is in the public contract and `mcp_exposed`; it then
   appears in `operations.MCP_OPERATIONS` automatically.
2. Add a tool function to the right domain module: `@runtime.dossier_errors`,
   typed parameters from `schema.py` and the generated request model.
3. Register it with `runtime.register_tool(fn, "<operation_id>")` - at import
   for reads, inside `register_writes()` for writes.
4. Destructive tools take `confirm: Confirm = False` and call
   `runtime.require_confirm`.
5. Add a shaping test to `tests/test_tools.py` and update the README tool list.
6. Run `uv run pytest -q`, then regenerate golden files only if the surface
   change is intentional.

## Docs index

| Doc | Trust | Consult when |
| --- | --- | --- |
| `README.md` | Live | Configuring the server, result envelopes, exclusions |
| `.env.example` | Live | Adding or renaming an environment variable |
| `pyproject.toml` | Live | Dependencies, scripts, Python version |
| `AGENTS.md` | Live | Commands, layout, conventions, verification tiers |

Code and this instruction file win over Live docs; Live docs win over
`README.md` prose where they disagree. If you change a convention, change this
file in the same commit.

## Releasing

The image workflow is tag-gated (`dossier-mcp-v<version>`) and
operator-gated (`ghcr-dossier-mcp` environment); it has never been run and no
image is published. Bump `version` in `pyproject.toml` and `_version.py`
together. After an operator publishes a digest, the mcp-gateway catalog entry
and the hub `ghcr` edge are added with that real digest - never before.