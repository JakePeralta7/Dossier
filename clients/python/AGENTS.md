# AGENTS.md

Guidance for AI agents working on `dossier-client` (`clients/python`).

## This is an independent uv project

`clients/python` has its own `pyproject.toml`, `uv.lock` and `.venv`, exactly
like the future `mcp/dossier-mcp`. It is **not** a uv workspace member: do not
add `[tool.uv.workspace]` anywhere, and run uv commands from this directory.

## Commands

- Install: `uv sync --group dev` (Python >= 3.14).
- Lock: `uv lock` (commit `uv.lock`).
- Lint/format: `uv run ruff check .` and `uv run ruff format --check .`.
- Types: `uv run mypy src`.
- Layering: `uv run lint-imports` (contracts live in `[tool.importlinter]`).
- Registry: `uv run python -m dossier_client.registry --check` prints the
  operation table and validates it.
- Generated models: `uv run python scripts/generate_models.py`; freshness:
  `uv run python scripts/generate_models.py --check`.
- API contract: `uv run python scripts/check_openapi_contract.py` cross-checks
  the registry against `contracts/openapi-v1.json` (registered-but-missing
  and unexplained-unregistered are both failures).
- Tests: `uv run pytest -q` (no network, no real sleeps).
- Build: `uv build --no-sources`, then `uv run python scripts/check_wheel.py`.

## Layout

- `src/dossier_client/models/` -- generated wire models only (`_generated.py`
  comes from the public contract; never hand-edit it).
- `src/dossier_client/errors.py` -- the error hierarchy and the single
  envelope parser.
- `src/dossier_client/transport.py` -- protocols, httpx implementations,
  timeouts and base-URL normalization.
- `src/dossier_client/retry.py` -- retry classification and backoff policy.
- `src/dossier_client/pagination.py` -- `Page[T]` and capped iteration.
- `src/dossier_client/paths.py` -- token-forbidden families and raw-path
  validation (a deliberate copy of the server policy; ADR 0022 forbids a
  shared runtime package).
- `src/dossier_client/registry.py` -- `Operation`, `OperationRegistry`,
  response/pagination enums, validation and the `--check` CLI.
- `src/dossier_client/operations.py` -- the default operation table as data,
  covering the entire public contract.
- `src/dossier_client/executor.py` -- operation resolution, plugin pipeline,
  retry owner, typed `OperationResult` and error mapping.
- `src/dossier_client/plugins/` -- `base.py` (protocol, contexts, ordered
  chain) and `builtin/` (auth, correlation, redaction, read-only guard, URL
  guard).
- `src/dossier_client/resources/` -- typed methods that only call
  `executor.execute(operation_id, ...)`; each class declares `operation_ids`.
- `src/dossier_client/client.py` -- `DossierClient` / `AsyncDossierClient`,
  including the guarded `request_raw` download escape hatch.
- `src/dossier_client/testing.py` -- fake transports for consumers' tests.
- `scripts/generate_models.py` -- thin adapter over `quoin_devtools.client`
  codegen/freshness helpers; reads `../../contracts/openapi-v1.json`, writes
  `models/_generated.py`.
- `scripts/check_openapi_contract.py` -- registry vs public contract
  coverage, exclusions, path/query parameters and model checks, delegating
  generic report/OpenAPI/model helpers to `quoin_devtools.client`/`openapi`.
- `scripts/check_wheel.py` -- thin adapter over `quoin_devtools.client`
  distribution inspection plus Dossier's exact source-tree contents, duplicate
  entry, RECORD and wheel CLI policies.

Layering (enforced by import-linter): models at the bottom, then errors,
transport, registry/plugins/pagination, executor, resources, client. `models`
never imports the rest of the package; `plugins` never imports `transport`;
nothing imports the server (`app`) or the MCP package.

## Conventions

- Never import the Dossier server (`app`) or `dossier_mcp`: the client talks
  to a URL, never to in-process server code.
- Runtime generic transport/retry/testing/redaction primitives come from the
  exact-pinned PyPI dependency `quoin-client==0.1.0`; keep Dossier-owned error
  taxonomy/messages, registry/operation semantics, plugin policy/interfaces,
  base-URL/path/auth rules, generated models, resources, facade and scripts.
- No network and no sleeps in unit tests; use `tests/fakes.py` and
  `dossier_client.testing`.
- TLS verification is always on and redirects are always off; do not add a
  switch for either.
- The operation table covers every operation of the public contract with the
  contract's operation id verbatim. A new contract operation needs an
  operation entry, a generated model and (ideally) a typed resource method.
- The token is a `SecretStr` and never appears in reprs, logs or errors.
- Keep the one-version-source rule: `version` lives in `pyproject.toml`, and
  `dossier_client.__version__` reads the installed metadata.

## Releasing

Releases are tag-gated (`dossier-client-v<version>`) and published to PyPI
with Trusted Publishing after the `pypi-dossier-client` environment is
approved; there is no API token anywhere. The workflow is
`.github/workflows/publish-dossier-client.yml`: it re-runs the client gates,
checks the tag against `pyproject.toml`'s `version`, builds with
`uv build --no-sources`, inspects the wheel, uploads the artifact, and
publishes it from an environment-protected job that never checks out source.
Never delete a release -- yank it and publish a patch (PEP 592). The changelog
entry ships in the same change as the code.