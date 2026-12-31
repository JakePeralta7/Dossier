# Changelog

All notable changes to `dossier-client` are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html): the
major version tracks the Dossier public API path major (1.x is `/api/v1`).

## [Unreleased]

### Changed

- Adopted the exact-pinned runtime dependency `quoin-client==0.1.0` (PyPI, no
  path/workspace source) and regenerated the client `uv.lock`. Generic transport
  primitives (httpx wrappers with TLS verification on, redirects off,
  `trust_env` off, cookies never replayed and bounded response reads),
  retry-safe constants, shared testing fakes and redaction primitives now come
  from `quoin-client`; Dossier keeps its own error taxonomy/messages, registry,
  executor, pagination, plugin interfaces, URL/path policy, base-URL/auth
  defaults, generated models, operations/resources, client facade and
  codegen/contract/wheel scripts. Quoin `ConfigurationError` and
  `ResponseTooLargeError` are mapped to Dossier's error taxonomy, and
  secret-bearing values remain redacted from reprs/errors.

- Development scripts now use the exact-pinned dev dependency
  `quoin-devtools==0.1.0` (PyPI, zero core runtime dependencies; `uv.lock`
  refreshed): `scripts/generate_models.py` delegates deterministic generator
  command construction, isolated ruff formatting/lint cleanup, freshness
  checking and the `--output`/`--check` CLI to `quoin_devtools.client` while
  preserving Dossier's repo-root paths, `--allow-extra-fields` generator options,
  no `__all__` append and committed `_generated.py` byte-for-byte. Observable
  CLI wording now follows the shared helper: `--check` prints
  `<path> is current.` on stdout when fresh and
  `<path> is stale (regenerate with the repository's generate_models script)`
  on stderr (including a missing output) when stale; write mode still prints
  `generated <path>`. `scripts/check_openapi_contract.py` derives its report
  from `quoin_devtools.client.ContractReport`, uses shared schema
  normalization/indexing, ref resolution, path-parameter checks,
  request/success schema extraction and generated-model checks, and iterates
  contract operations through `quoin_devtools.openapi.iter_operations` while
  keeping Dossier's registry, exclusions, method-scope, query-parameter,
  response-kind/pagination, request-body identity and exact operator report
  layout/counts. Shared diagnostics now accept path-item-level parameter
  declarations and use "contract" wording (for example
  `contract path parameter ... is not declared on the operation`,
  `operation path parameter ... does not appear in ...`, `has no schema in the
  contract`); `scripts/check_wheel.py` delegates the pyproject-derived
  distribution spec, wheel name/metadata/forbidden-entry/required-entry checks
  to `quoin_devtools.client` while keeping Dossier's exact `py3-none-any`
  wheel name, duplicate-entry, exact source-tree contents/unexpected package
  files, single-METADATA, RECORD and CLI policies (still wheel-only).

### Added

- Independent `uv` project for `dossier-client` under `clients/python`, with
  its own `pyproject.toml`, `uv.lock` and virtual environment (not a workspace).
- Deterministic Pydantic wire models generated from the committed public
  contract `contracts/openapi-v1.json`, with a `--check` freshness gate.
- Operation registry covering the entire public contract with stable contract
  operation ids, path-parameter declarations, scope/method validation, MCP
  exposure metadata and a `--check` CLI.
- Transport protocols and httpx implementations with TLS verification always
  on, redirects always off, bounded timeouts and `/api/v1` base-URL
  normalization.
- Typed RFC 9457 error hierarchy preserving `code`, `detail`, `request_id`
  and field `errors`, with the canonical status mapping.
- Retry policy for safe methods only, with exponential backoff, full jitter,
  a total budget and a capped `Retry-After`.
- Pagination normalization for the `Page[T]` envelope plus capped iteration.
- Plugin chain with built-in URL guard, bearer auth (`SecretStr`), correlation,
  redaction and read-only guard plugins.
- Sync and async executors, typed resources, `DossierClient`/
  `AsyncDossierClient` facades and fake transports.
- `scripts/check_openapi_contract.py` cross-checking registry coverage,
  exclusions, path parameters and wire models against the public contract.
