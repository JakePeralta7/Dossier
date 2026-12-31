# Changelog

All notable changes to `dossier-mcp` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Dev/CI tooling now uses the exact-pinned `quoin-devtools==0.1.0` dev
  dependency (PyPI, zero core dependencies): `tests/test_ci_parity.py` uses
  `quoin_devtools.ci_parity` for workflow job/step parsing and required-gate
  comparison while retaining its MCP job, working-directory, full-SHA action
  pin and Dependabot checks. `uv.lock` regenerated from PyPI; adoption/pin
  tests added.

## [0.1.0]

### Added

- stdio MCP server over `dossier-client` exposing the public `/api/v1`
  operation set: 27 read tools and 37 write tools (registered only when
  `DOSSIER_READ_ONLY=false` and a token is configured), with
  `READ_ONLY`/`WRITE_SAFE`/`WRITE_DESTRUCTIVE` annotations derived from the
  client registry and `confirm=true` on every destructive tool.
- Fail-closed operation table (settings/setup/auth/token/editor-capability/
  media/download/multipart families unreachable), `ReadOnlyGuard` at the
  client seam, coded RFC 9457 error mapping, correlation ids and secret
  redaction.
- Environment-only settings, golden tool/error snapshots, fake-client tests,
  an opt-in live integration suite, a digest-pinned non-root Dockerfile and an
  operator-gated GHCR workflow (nothing published).
