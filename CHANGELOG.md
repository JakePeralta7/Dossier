# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Analysis-chain stage order, best-effort flags, segment ends and gates now live in
  dependency-free `app/core/task_descriptors.py` (`ChainStageDescriptor` plus
  `select_chain_stage_kinds`); `app/services/jobs_validation.py` derives
  `ANALYSIS_STAGES`/`_ANALYSIS_STAGE_MAP` from those descriptors and
  `JobsChain._resolve_chain_stages` delegates to the selector, preserving all
  persisted stage keys, chain ordering and gating behavior.
- The independent `clients/python` (`dossier-client`) project now exact-pins
  `quoin-devtools==0.1.0` in its dev dependency group (PyPI, zero core runtime
  dependencies; `clients/python/uv.lock` refreshed and
  `mcp/dossier-mcp/uv.lock` path-dependency metadata refreshed).
  `scripts/generate_models.py`
  delegates deterministic generator invocation, isolated ruff formatting,
  freshness checking and the `--output`/`--check` CLI to
  `quoin_devtools.client` while preserving Dossier's paths,
  `--allow-extra-fields` option policy, no `__all__` append and committed
  generated models (zero diff); `--check` now uses the shared wording
  (`<path> is current.` on stdout, stale/missing message on stderr).
  `scripts/check_openapi_contract.py` uses the shared `ContractReport` base,
  operation iteration, schema normalization/indexing, ref resolution,
  path-parameter and generated-model checks while keeping Dossier's registry,
  exclusions, method/query/response/request policies and exact report layout;
  path-item-level parameter declarations are accepted and delegated
  diagnostics use "contract" wording. `scripts/check_wheel.py` delegates the
  pyproject-derived distribution spec and generic wheel name/metadata/
  forbidden-entry/required-entry checks to `quoin_devtools.client` while
  keeping Dossier's exact `py3-none-any` name, duplicate-entry, exact
  source-tree contents, single-METADATA, RECORD and CLI behavior (still
  wheel-only). The CI `client` job and `publish-dossier-client.yml` already
  install the locked `clients/python` dev environment before invoking the
  scripts/build; tests now pin that ordering and project-environment usage.
- Root dev tooling adds the exact-pinned `quoin-devtools==0.1.0` dev dependency
  (PyPI, zero core dependencies, dev-only so the `--no-dev` runtime images stay
  unchanged). `tools/export_openapi.py`, `tools/export_public_api.py` and
  `tools/export_job_kinds.py` delegate deterministic JSON rendering/freshness,
  write/check semantics, path selection, unreferenced-schema pruning and
  operation-ID/security validation to `quoin_devtools.openapi`; host-owned app
  bootstrap, public allowlist/path/JSON-media policy, runtime security
  decoration (`app/api/openapi.py`) and the job-kind catalog projection remain
  local. Committed OpenAPI, public-contract and job-kind artifacts are
  unchanged; host-specific `--check-types` TypeScript verification and local
  test fixtures remain Dossier-owned.
- `tests/conftest.py` now delegates disposable test-database URL normalization
  and the fail-closed `_test`/destructive-name guard to exact-pinned
  `quoin_devtools.pytest_helpers.require_destructive_database_url` (with the
  explicit `DOSSIER_TEST_ALLOW_DESTRUCTIVE=1` override and credential-safe
  errors). Dossier keeps its `DOSSIER_TEST_DATABASE_URL` env name and container
  default, Alembic migration/seed, savepoint transaction isolation, settings
  reset table targets, data-root isolation and client fixtures. DB-free
  adoption/subprocess tests cover the default, URL normalization, non-`_test`
  rejection, exact override acknowledgement and non-PostgreSQL rejection; test
  modules reuse the guarded URL instead of duplicate env fallbacks.
- Dev/CI tooling in the independent `mcp/dossier-mcp` uv project uses the
  exact-pinned `quoin-devtools==0.1.0` dev dependency (PyPI, zero core
  dependencies): its `tests/test_ci_parity.py` delegates workflow job/step
  parsing and required-gate comparison to `quoin_devtools.ci_parity` while
  preserving the MCP job/working-directory, action-pin and Dependabot
  assertions. Root `tests/test_ci_integrity.py` keeps its YAML workflow
  metadata checks because they cover fields outside `ci_parity`'s run-step
  parser.
- Repository structure normalized per hub ADR 0029: Alembic environment and
  revisions moved from `migrations/` to `alembic/` (with `alembic.ini`
  `script_location = alembic`), the local-dev overlay is
  `compose.override.yaml`, shared-root-context images live under
  `docker/<service>.Dockerfile` with matching `.Dockerfile.dockerignore` files, the
  public contract is at `contracts/openapi-v1.json`, topic docs live under
  `docs/`, and secrets/exports/third-party/ignore rules were tightened.

### Added

- ADR 0023 test-suite health baseline and ratchets (`docs/test-suite-health.md`,
  `tests/suite_health.json`, `tests/quarantine.json`,
  `tests/contract_surface.json`): measured runtime/slowest tests, slow lane
  with `pytest.mark.slow`, owner+expiry quarantine validation, 80% changed-line
  diff coverage, sampled critical-module mutation floors, invariants register,
  public-surface-to-test map (OpenAPI v1, MCP tools, error envelopes, client
  exports) and diff-added new-test justification gate. CI enforces the PR-lane
  runtime budget, diff coverage, contract/invariant/quarantine registers and
  new-test gate; the nightly workflow runs the slow lane and critical-module
  mutation floors. Adds dev-only `coverage>=7.18.1,<8`.

- Automated backup/restore round-trip drill: `tools/backup_restore/run_drill.py`
  runs real `pg_dump -Fc`/`pg_restore --clean --if-exists`, config-directory copy
  and S3-compatible bucket object backup/restore against disposable services,
  simulates loss, verifies Alembic revision/table row checksums/constraints/
  extensions/encrypted-secret decryption (and wrong-key failure) and boots the
  restored API (`/health`, `/readyz`, restored resource read). Fail-closed guards
  cover the `_test` database name, loopback-only object storage endpoint, missing
  prerequisites and verified cleanup, with a sanitized JSON report. CI runs it in
  the visible `backup-restore` job against pgvector Postgres, Valkey and
  digest-pinned RustFS; unsupported storage paths are documented in
  `docs/infra.md`.

- Standalone `dossier-mcp` stdio MCP server (`mcp/dossier-mcp`, its own uv
  project and CI job) over `dossier-client`: read-only by default,
  registry-derived tool annotations, destructive tools gated by
  `confirm=true`, coded RFC 9457 errors with token redaction, and a
  fail-closed operation table that never exposes settings, setup, auth/token
  lifecycle, editor-capability, media/download or multipart routes. Ships a
  digest-pinned non-root Dockerfile and an operator-gated GHCR workflow (no
  image is published).

- Programmatic access: hashed, scoped, revocable, expiring `dos_` API tokens
  (`auth_tokens`, migration `0026`) with Bearer authentication that takes
  precedence over the session cookie (uniform 401, no fallback), CSRF waived
  only after database validation, `read`/`write` scopes, a forbidden-path
  policy for settings/setup/token-management/OIDC/logout/editor-capability
  routes (with the legacy auth tree fail-closed except the session probe),
  one-minute `last_used_at` throttling, and session-only token management
  (`GET/POST /api/auth/tokens`, `DELETE /api/auth/tokens/{token_id}`, Page
  envelope on the list) plus a Settings API-access card (one-time reveal,
  list, revoke, expiry). Adds the
  additive allowlisted `/api/v1` surface, the committed public contract
  `contracts/openapi-v1.json` with `bearerAuth`/`cookieAuth`, an
  OpenAPI security-scheme enrichment, and `dos_` log redaction. Records DD4
  in `docs/architecture.md` against hub ADR 0022.

- Settings persistence and API: PostgreSQL-backed runtime settings, encrypted
  secrets and setup state (migration `0025`) with a global revision,
  bootstrap `DOSSIER_SETTINGS_KEY` encryption, one-time names-only legacy
  import from `settings.json`/secret files/`DOSSIER_*` env, and read-only
  deployment facts. `GET`/`PUT /api/settings` with section/field metadata,
  all-or-nothing validation, revision/ETag conflicts (409), write-only
  secrets (keep/replace/clear), restart-required metadata, and
  `POST /api/settings/test-s3` draft probes that never persist.
- Settings UI: grouped editable sections (storage/S3 with draft connection
  test and model-artifact retry, matching, authentication/OIDC with
  write-only secret and cookie-secure toggle, processing limits/retention,
  jobs/editor) plus read-only deployment/operator facts, explicit save with
  dirty/reset, error summary with field focus, conflict reload and
  restart-required banners. First-run setup moved to a standalone `/setup`
  route (full-page `FirstRunShell`), and every other route redirects there
  until setup completes.
- Authentication (optional OIDC): authorization-code + PKCE gate
  (default off, complete pass-through when disabled, DD1 posture unchanged),
  `auth_users`/`auth_sessions` persistence with migration `0024` (sha256
  session-token hash only, CSRF token, 12 h idle / 7 d absolute sessions),
  session probe/login/callback/logout endpoints with signed state cookie,
  discovery/JWKS id_token validation (RS256/384/512) and id_token-only allowed
  groups, fail-closed misconfiguration (`auth_misconfigured`), API/WebSocket gate
  with CSRF enforcement, SPA login screen plus signed-in identity/Logout, and
  operator/security/architecture documentation.
- Identity: faceprint seeds, fitted-bar auto-assign with derived seats and
  seat-cascade corrections (show-wide desired set, pagination, honest fitted
  bar); per-modality face and voice match thresholds, AS-norm and quality
  calibration for voice scoring, and face/voice identity suggestions in review.
- Identity / first-run setup guards: setup endpoints gated by token and
  loopback checks, setup token minted per boot in memory, and budgeted
  setup-token attempts. OIDC provider integration is covered by the
  authentication entry above.
- Health and readiness: canonical `/readyz` with a 2s bound and
  `Cache-Control: no-store`, setup- and S3-aware readiness responses, and
  `X-Request-ID` echo/generation on every response.
- Backup and restore documentation: operator `pg_dump`/`pg_restore`
  procedure covering `pgdata`, the `config` volume and the bucket together,
  with pool-budget, retention and restore-drill documentation (DT9).
  Automated backup scheduling remains deferred; no backup producer is claimed.
- Database persistence: explicit `max_connections` ceiling with pool-budget
  documentation (DT9), and Alembic runs serialised on a session advisory lock
  with a single-head guard (DT9).
- Frontend convergence: TanStack Query adoption with a bundle budget and
  320px reflow fixes (DT7), MappingPage rendered from query data with draft
  reconciliation as a pure transform, a 320px Playwright gate with Models
  `renderCard`, StatsPanel cards and touch targets (T74-DO), and API client
  F2 timeout/signal handling, dual-read errors and explicit 204 responses (DT5).
- API contract: frozen `ErrorOut` error envelope documented, with an
  `oasdiff` breaking-change gate in CI (DT6).
- Jobs and pipeline: analysis stages chained behind a durable root row with
  pump repair, stage-weighted root progress, resume of failed chains in place,
  and pipeline root/stage detail surfaced in the web UI.
- Observability and runtime: JSON logging for every long-lived Dossier
  process with compose log rotation pinned (DT8); compose LAN-direct bind
  default, hardened worker tmpfs and `read_only` close-out (DT10).
- Governance: `CODEOWNERS` and PR template (T78-M), AGENTS/CI gate parity
  with DD1/DD2 records (DT12), and the Playwright 320px command documented
  in `AGENTS.md` (T74-DO).

### Changed

- API errors: problem envelopes, validation flattening and FastAPI responses
  now build on the exact-pinned `quoin-web[fastapi]==0.1.0` package. Dossier
  keeps its host-owned `ErrorOut`/`FieldErrorOut`/`errors(...)` OpenAPI
  contract, error codes/statuses, `HTTPError` header/status normalization,
  request-id carrier, safe 500 behavior and OpenAPI schema unchanged. Request
  validation adopts quoin-web's safe policy: allowlisted static Pydantic
  messages are kept (credential-redacted), parsing/custom-validator details
  collapse to `invalid value` instead of echoing submitted input,
  non-identifier location segments (including map keys and hyphenated/header
  aliases such as `If-Match`) become `<key>` and extra-forbidden keys
  `<extra>`, and the non-object-body field fallback stays `request`; tests
  cover the safe policy, request-id isolation and the exact package pin.

- Logging, log redaction and request-id plumbing now build on the
  exact-pinned `quoin-web[fastapi]==0.1.0` package: the JSON formatter,
  redaction policy/filter/exemption, request-id contextvar/filter/middleware
  and request-id validation/generation helpers are shared, while Dossier keeps
  thin host subclasses/wrappers for its policy and installation. The fleet log
  field set keeps uvicorn access `status_code`, the readable one-shot
  `dossier.setup` setup-token line (with extras/exceptions still redacted),
  `?token=` lowercase redaction, `dos_` token redaction, multi-entrypoint
  API/arq worker installation and the preserved request-id
  echo/generate/reset/header/500 house-envelope contract (Dossier still injects
  its stricter pattern that rejects `:`, and keeps the stock-access-formatter
  patch and per-request handler refresh because quoin-web does not own them).
  Intentional observable differences are pinned by tests: the shared formatter
  now includes redacted caller `extra=` fields (previously dropped), the
  shared policy preserves a credential's original separator
  (`api_key: [REDACTED]`), the shared filter renders/marks the exempt setup
  message and collapses its raw args, and the formatter emits `request_id`
  only from the bound shared context (ignoring an unbound stamped attribute).
  On the filter/stock AccessFormatter path the access logger retains its
  quoted request line while still scrubbing arguments/extras/exceptions
  through the shared policy; on the JSON formatter path the shared second-pass
  redaction collapses a token-bearing quoted request line (longer than the
  quoted-literal threshold) to `[REDACTED]`. The separate training worker
  keeps its mirror formatter because its Python >=3.11 environment and image
  do not install `quoin-web` (requires >=3.14).
- Backend: the SPA CSP `connect-src` Host predicate now comes from the
  exact-pinned `quoin-net==0.1.0` package (`host_header_is_safe`) instead
  of a local regex; the emitted policy is unchanged.
- Web build: `@jakeperalta7/ui-components` bumped to `1.0.3`; the Vite
  tooling relative-import workaround is dropped now that the published
  tooling is JS-only.
- Web: `@jakeperalta7/ui-components@1.0.1` (exact pin) is consumed from the
  public npm registry instead of the `web/ui-components` git submodule: Vite
  plugins, the `@ui` alias/tsconfig paths, stylesheet imports and the
  token/contrast checks all resolve from the installed package. No install
  auth is required; the `web/icons` submodule is unchanged.
- OIDC and cookie security are now runtime settings edited in the Settings UI
  (client secret write-only, encrypted in PostgreSQL) instead of environment
  variables; the settings API refuses to enable OIDC without issuer, client id
  and redirect URI. Compose now forwards only bootstrap environment variables,
  and the `config` volume is legacy state (OIDC state key plus import-only
  archives).
- Documentation/governance: README LAN-direct bind warning with the loopback override,
  `SECURITY.md` private reporting route, bug-report template requiring synthetic
  fixtures only, completed `THIRD_PARTY_NOTICES.md`, and check lists consolidated
  into the single `AGENTS.md` Verification source.

- Compose: worker tmpfs sized from the transcribe worst case (DT10 fix
  round 1).
- Frontend: completed-jobs query primed on the null sentinel and
  MappingPage reconciliation applied atomically (DT7 fix rounds 1-2).

### Removed

- API error envelope legacy members: `fields` is gone from problem bodies
  and from `ErrorOut`, and setup error bodies no longer carry
  `error_code` (the identifier moves to the canonical `code`). Field errors
  stay in the canonical `errors` array; success-body `error_code` /
  `models_error_code` are unchanged. Generated clients lose `fields`
  (breaking for external readers).

### Fixed

- CI and tooling: add `onnx.*` to the mypy `ignore_missing_imports`
  override for training (`3302486`); add `pyyaml` to the dev extra for
  test collection (`278cbab`); clear remaining Biome lint errors
  (format and organizeImports); use template literals in CarryoverPanel;
  resolve `CREATE_NEW_PROCESS_GROUP` via `getattr` for Linux mypy.
- Web/checks: ruff format gate, training mypy and scanner jobs in CI (DT4).

