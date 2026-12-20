# Changelog

All notable changes to `dossier-client` are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html): the
major version tracks the Dossier public API path major (1.x is `/api/v1`).

## [Unreleased]

### Added

- Independent `uv` project for `dossier-client` under `clients/python`, with
  its own `pyproject.toml`, `uv.lock` and virtual environment (not a workspace).
- Deterministic Pydantic wire models generated from the committed public
  contract `docs/api/public-v1.openapi.json`, with a `--check` freshness gate.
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
