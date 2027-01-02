# Test-suite health and ADR 0023 ratchets

Dossier adopts the ecosystem hub ADR 0023
(`docs/decisions/0023-test-suite-right-sizing.md` in the master hub):
test suites are right-sized for confidence per CI minute, not test count.
This document records Dossier's measured baseline, its numeric ratchets and
the keep-list/evidence rules that govern test consolidation or removal.
Machine-readable thresholds and registers live in
[`tests/suite_health.json`](../tests/suite_health.json),
[`tests/quarantine.json`](../tests/quarantine.json) and
[`tests/contract_surface.json`](../tests/contract_surface.json); the CI and
local verification gates fail closed on drift.

## Baseline (fixed commit)

- Base commit: `ed3f79b` (`main`), measured 2027-01-02 on Python 3.14.4,
  `coverage==7.18.1`, against a disposable `pgvector/pgvector:1.0.0-pg19`
  PostgreSQL database whose name contained `_test`.
- Layers (static inventory): root pytest suite under `tests/` (SQLAlchemy/
  Postgres-backed API/service/repository tests plus pure unit/contract tests),
  real E2E (`tools/e2e/run_real_journey.py` with `web/e2e-real` against real
  Postgres/Valkey), independent `clients/python` pytest suite, independent
  `mcp/dossier-mcp` pytest suite, and the React/Vitest/Playwright `web/`
  suite. The backend pytest suite is the runtime/coverage ratchet target here;
  the independent client/MCP projects keep their own CI jobs and are covered
  by the contract-surface map.

### Runtime, slowest tests and flake history

Reproduce (with `DOSSIER_TEST_DATABASE_URL` pointing at an isolated empty
`*_test` PostgreSQL database; on an idle host the plain command is the PR-lane
baseline, and the coverage command is the CI PR lane):

```sh
uv run pytest -q --junitxml=pytest-report.xml --durations=50
uv run coverage run --branch --source=app -m pytest -q -m "not slow" --junitxml=pytest-report.xml
```

- Baseline measurement note: because the shared measurement host was severely
  CPU-starved, the baseline was run as four disjoint test-file chunks in
  parallel, each against its own disposable `*_test` database (`tests/test_*.py`
  partitioned by test-definition count; JUnit reports
  `baseline-p{1..4}-junit.xml`). Per ADR 0023 the fixed commit is `ed3f79b`;
  the four JUnit files contain 2,870 cases total, which includes all **13**
  uncommitted `tests/test_suite_health.py` ratchet tests added in this
  branch. Excluding those 13 cases, the base-commit inventory is **2,857
  collected = 2,671 passed + 185 skipped + 1 failed** (the 185 are
  environment/capability `skipif`/conditional gates, primarily
  ffmpeg/ASR/Docker/S3 fixtures). The single base failure was
  `tests/test_quoin_devtools_adoption.py::test_conftest_guard_normalizes_and_accepts_disposable_urls`,
  whose internal subprocess timed out after 30s under host CPU starvation;
  the other two recorded failures were the new ratchet tests
  `test_runtime_ratchet_enforces_budget_cap_ceiling_leak_and_quarantine` and
  `test_slow_lane_and_ci_wiring_are_pinned` before this branch's manifest was
  finalized (the third failure was the base subprocess timeout, not a ratchet
  test). Environment/working-tree drift is reported separately from repository
  failure here. The four-chunk JUnit suite wall-time sum was **4,044.97s**,
  while the four chunk logs' user CPU times sum to **279.0s**
  (`86.21 + 60.24 + 66.25 + 66.30`, including the 13 ratchet tests; the
  earlier handoff's 273.9s omitted `lib`/child user time or mis-summed — this
  is the direct chunk-log sum). Wall time includes severe CPU-starvation
  waits, not test work, so the numeric budget below is set from the CPU-time
  baseline with headroom rather than that contended wall sum.
- Slowest base-commit cases by JUnit testcase wall time under that contention
  (includes setup/call/teardown; excludes the 13 new ratchet tests; values are
  contended wall time, not call-time comparisons on an idle runner):
  - `tests/test_migrations.py::test_show_resource_schema`: 232.75s
  - `tests/test_setup_auth_state.py::test_router_source_has_no_lock_call_or_removed_globals`: 189.9s
  - `tests/test_asr.py::test_split_text_respects_the_cap_and_prefers_sentence_ends`: 116.4s
  - `tests/test_settings_store.py::test_first_request_lazy_legacy_import_and_s3_settings_endpoint`: 94.78s
  - `tests/test_tracks.py::test_analysis_tasks_are_registered_on_expected_queues`: 92.59s
  - `tests/test_api_setup.py::test_trusted_hosts_parsing_defaults_and_persisted_exclusion`: 89.78s
  - `tests/test_settings_api.py::test_legacy_settings_get_endpoints_stay_compatible_with_shared_data`: 89.44s
  - `tests/test_migrations.py::test_head_tables_extensions_vectors_and_uuid`: 82.88s
  - `tests/test_migrations.py::test_transcript_pointer_columns_on_a_populated_database`: 68.79s
  - `tests/test_migrations.py::test_face_track_provenance_shape_0016`: 68.35s
- Full-suite coverage percentage was **not measured** in this local baseline
  (explicitly incomplete, not silently passed); the critical-module focused
  statement+branch coverage table below is the recorded coverage baseline, and
  the enforced coverage ratchet is changed-line diff coverage.
- Slow-lane selection: tests with the highest baseline JUnit wall time, plus
  migration/subprocess/import-heavy cases, are marked `pytest.mark.slow`
  (**15 test functions / 24 collected cases** at baseline) so the PR lane
  excludes them; the nightly workflow runs the slow lane. The admission
  threshold (`slow_lane_threshold_seconds` 4.0s) is advisory guidance for
  future additions, while the enforced per-test JUnit wall cap is 60s for any
  non-slow testcase. The static gate checks both directions: listed tests must
  be marked, and any `pytest.mark.slow` test must be listed.
- Flake history: `git log --all --oneline` has no flake/quarantine fix commits
  for the suite at this baseline, and the suite's remaining `skipif`/conditional
  skips are explicit environment/capability gates (ffmpeg/ASR model/
  Docker/S3/REDIS availability), not flakes. There is no hosted 20-30 CI-run
  history in this local baseline; the quarantine register starts empty and
  the gate enforces the policy for all future flakes.

### Critical-module coverage

Reproduce focused coverage for the measured critical modules (the same focused
targets listed in `mutation_floors`):

```sh
uv run coverage run --branch --source=app -m pytest -q \
  tests/test_oidc.py tests/test_oidc_conformance.py \
  tests/test_auth_tokens.py tests/test_config.py \
  tests/test_settings_errors.py tests/test_settings_runtime_snapshot.py \
  tests/test_face_clusters.py
uv run coverage report --include='app/core/oidc.py,app/core/auth_tokens.py,app/core/settings_crypto.py,app/services/face_clusters.py'
```

Focused statement+branch coverage at baseline:

| Critical module | Stmts | Miss | Branch | BrPart | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `app/core/oidc.py` | 415 | 44 | 148 | 14 | 86% |
| `app/core/auth_tokens.py` | 98 | 1 | 34 | 0 | 99% |
| `app/core/settings_crypto.py` | 35 | 1 | 10 | 1 | 96% |
| `app/services/face_clusters.py` | 106 | 1 | 40 | 1 | 99% |

Global line coverage is a secondary observation, never a KPI or gate.

### Mutation baseline and floors

The offline toolchain has no `mutmut`/`cosmic-ray` dependency, so Dossier uses
the deterministic sampled AST-operator probe `tools/mutation_probe.py`
(comparison swaps, `and`/`or` swaps and boolean-constant flips, excluding
keyword-argument flags; up to 4 sampled mutants per critical module (2 for
`app/core/settings_crypto.py`, which has only 2 operator candidates) across the
module's focused test targets; original source bytes restored after every run;
fail-closed on an unknown module, missing module/targets or a non-green
unmutated baseline). This is a sampled, tool-relative baseline; compare only
like-for-like runs and review survivors periodically.

```sh
DOSSIER_TEST_DATABASE_URL=postgresql+psycopg://.../dossier_test \
  uv run python tools/mutation_probe.py --check --json /tmp/mutation.json
```

| Critical module | Operator candidates | Sampled | Killed | Baseline score | Floor | Focused test targets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `app/core/auth_tokens.py` | 22 | 4 | 4 | 100.0% | 90% | 11 pure token/scope/path tests in `tests/test_auth_tokens.py` |
| `app/core/oidc.py` | 77 | 4 | 3 | 75.0% | 65% | `tests/test_oidc.py`, `tests/test_oidc_conformance.py` |
| `app/core/settings_crypto.py` | 2 | 2 | 1 | 50.0% | 40% | `tests/test_config.py::test_secret_crypto_round_trip_and_missing_key_fail_closed` |
| `app/services/face_clusters.py` | 18 | 4 | 4 | 100.0% | 90% | 11 pure clustering tests in `tests/test_face_clusters.py` |

Sampled survivors at baseline were `app/core/oidc.py:629` (`boolop Or`) and
`app/core/settings_crypto.py:45` (`boolop Or`), recorded for periodic review
rather than treated as automatic deletion evidence.

Floors are set ~10-20 points below the measured sampled baseline (rounded
down to 5) to allow code evolution while preventing regressions until the next
periodic mutation review. `mutmut`/`cosmic-ray` may replace the sampled probe
when available; floors must then be re-baselined, not carried over.

## Ratchets enforced in CI and local verification

| Ratchet | Threshold/config | Enforcement |
| --- | --- | --- |
| PR-suite runtime budget | 900s for the Python PR lane (`coverage run --branch --source=app -m pytest -q -m "not slow" --junitxml=pytest-report.xml`); minimum expected PR-lane count 2,833 cases (baseline 2,857 total minus 24 slow cases); JUnit per-test wall cap 60s | `tools/check_runtime_budget.py` reads the JUnit report (wall time, including setup/call/teardown); fails over budget, below minimum/truncated count, over per-test cap, over test-count ceiling, on a leaked slow test, or on ownerless/expired quarantine |
| Slow lane | `pytest.mark.slow`; PR `addopts = ["-m", "not slow"]`; slow-lane command `uv run pytest -q -m slow`; 15 slow test functions / 24 collected cases at baseline: `test_migrations.py::test_show_resource_schema`, `test_migrations.py::test_head_tables_extensions_vectors_and_uuid`, `test_migrations.py::test_transcript_pointer_columns_on_a_populated_database`, `test_migrations.py::test_face_track_provenance_shape_0016`, `test_migrations.py::test_edit_project_schema_0013`, `test_backends.py::test_face_affine_maps_landmarks_onto_the_arcface_template`, `test_backends.py::test_import_laziness_harness`, `test_settings_store.py::test_first_request_lazy_legacy_import_and_s3_settings_endpoint`, `test_settings_api.py::test_legacy_settings_get_endpoints_stay_compatible_with_shared_data`, `test_tracks.py::test_analysis_tasks_are_registered_on_expected_queues`, `test_setup_auth_state.py::test_router_source_has_no_lock_call_or_removed_globals`, `test_asr.py::test_split_text_respects_the_cap_and_prefers_sentence_ends`, `test_log_redaction.py::test_log_redaction_is_the_only_definition_site`, `test_quoin_devtools_adoption.py::test_conftest_guard_normalizes_and_accepts_disposable_urls`, `test_quoin_devtools_adoption.py::test_conftest_guard_rejects_non_postgres_urls_without_echoing_credentials` | Nightly workflow `slow-lane` job and local verification run the slow-lane command; `tests/suite_health.json` `slow_lane`; static gate checks listed->marked and marked->listed drift |
| Flake budget / quarantine | 0 new flaky tests; every quarantine entry requires `test`, `owner`, `reason`, future ISO `expires`; unregistered unconditional `skip`/`xfail` rejected at function, class and module `pytestmark` level plus `unittest.skip`/`expectedFailure`/`skipTest` (conditional `skipif` needs a reason) | `tests/quarantine.json` validated by `tests/test_suite_health.py` on every run and by `tools/check_test_suite.py` + `tools/check_runtime_budget.py` in CI |
| Diff coverage | 80% of changed executable `app/` lines (not a global percentage) | `tools/check_diff_coverage.py` reads `.coverage` and resolves the merge-base from CI base SHA / `origin/main` (zero-SHA and invalid bases handled fail-closed); changed `app/` files absent from coverage count as uncovered |
| Mutation floors | Floors on the 4 critical modules above | `tests/suite_health.json` `mutation_floors`; config gate validates module existence, floor <= measured baseline and targets; nightly workflow runs `tools/mutation_probe.py --check` |
| Invariants register | named test per invariant in `tests/suite_health.json` | `tools/check_test_suite.py` checks every invariant test resolves and layer is valid; `tests/test_suite_health.py` validates committed register |
| Contract-surface map | `tests/contract_surface.json`: every OpenAPI v1 operation (64), MCP tool (64), error-envelope table entry (6) and `dossier_client` export (54) mapped to a test | gate compares map against `contracts/openapi-v1.json`, `mcp/dossier-mcp/tests/golden/tools.json`, `web/src/test/error-envelopes.contract.json` and `clients/python/src/dossier_client/__init__.py`; missing/stale entries or missing tests fail |
| New-test justification | every diff-added test function in `tests/`, `mcp/dossier-mcp/tests/` and `clients/python/tests/` has a docstring naming the behaviour/failure mode it protects; constant/self-comparison tautologies rejected | `tools/check_test_suite.py --base` inspects diff-added tests since merge-base across all three test trees; PR checklist and review reject snapshot-only/mock-call-only tests |
| Soft test-count ceiling | 3200 collected backend tests (baseline 2857; minimum PR-lane count 2833); observed only, never a KPI | `tools/check_runtime_budget.py` hard-caps the JUnit test count and enforces the minimum PR-lane count; `tests/test_suite_health.py` validates the configured ceiling/minimum bounds; never used to delete coverage |

### Invariants register

Mirrored from `tests/suite_health.json`; each invariant keeps one named test
at the cheapest proving layer. Keep-list coverage (auth/authz/sessions/CSRF/
OIDC/encryption/redaction, migrations/backup/restore, concurrency/idempotency,
critical E2E journeys, public contracts and incident regressions) is never
removed without an equivalent replacement green.

| Invariant | Layer | Named test |
| --- | --- | --- |
| `auth_cookie_and_csrf_primitives` — Auth cookie writes use the shared attribute helper; CSRF comparison stays constant-time. | contract | `tests/test_auth_conformance.py::test_csrf_header_check_stays_constant_time` |
| `oidc_issuer_alg_jwks_fail_closed` — OIDC pins issuer, algorithm allowlist and JWKS selection; invalid tokens fail closed. | contract | `tests/test_oidc_conformance.py::test_jwks_fetch_and_key_selection_fail_closed` |
| `oidc_role_and_group_gate` — The optional OIDC gate protects API routes and fails closed when misconfigured; groups come from the id_token only. | api | `tests/test_auth_oidc.py::test_enabled_gate_protects_api_and_allows_public_paths` |
| `session_token_hashed_at_rest` — Raw session tokens are never stored; only hashes are persisted. | integration | `tests/test_auth_service.py::test_raw_session_token_is_never_stored` |
| `api_token_hash_only_and_scoped` — API tokens are stored as hashes, returned once, and scoped/forbidden-path policy is enforced. | api | `tests/test_api_auth_tokens.py::test_token_cannot_reach_management_settings_or_oidc` |
| `settings_secret_write_only_encryption` — Persisted settings secrets are encrypted at rest, write-only in responses and fail closed without a key. | api | `tests/test_settings_api.py::test_secret_set_keep_replace_clear_encryption_and_no_leaks` |
| `log_and_error_redaction` — Credential shapes are redacted from logs and error text without leaking secrets. | unit | `tests/test_log_redaction.py::test_formatter_redacts_credential_shapes` |
| `migration_round_trip` — Alembic downgrades to base and re-upgrades head cleanly with a single head. | integration | `tests/test_migrations.py::test_downgrade_to_base_removes_tables_and_reupgrades` |
| `backup_restore_round_trip` — Backup/restore drill verifies schema/data/bucket restoration and fails closed; CI runs the real round trip. | integration | `tests/test_backup_restore_drill.py::test_snapshot_comparison_detects_schema_data_and_alembic_drift` |
| `export_atomic_and_clearance_gate` — Label exports are atomic, require full clearance/consent, and a failed write keeps the previous set. | integration | `tests/test_labels.py::test_export_failure_mid_write_keeps_the_previous_set` |
| `roster_export_bundle_manifest_and_atomicity` — Roster export bundles publish manifest-first with per-file digests and neutral roster data. | integration | `tests/test_roster_export_bundle.py::test_export_builds_manifest_first_bundle_with_neutral_roster` |
| `face_cluster_constraints_and_determinism` — Face clustering respects cannot-links/operator constraints and is order-independent. | unit | `tests/test_face_clusters.py::test_compute_face_clusters_is_order_independent` |
| `identity_writes_serialized` — Identity writes serialize per episode and conflicting writes return 409 without silent loss. | integration | `tests/test_match_write.py::test_conflict_on_retryable_maps_retryable_sqlstate_to_conflict` |
| `critical_real_e2e_journey` — The real-backend critical journey stays unmocked and the CI job runs it against real Postgres. | e2e | `tests/test_ci_integrity.py::test_real_e2e_spec_is_unmocked_and_uses_no_fixed_sleeps` |

### Contract-surface-vs-test map

`tests/contract_surface.json` enumerates the public surface and at least one
proving test per entry:

- **OpenAPI v1**: every operation in `contracts/openapi-v1.json` (64 at
  baseline) maps to one or more test node ids; new/removed operations fail the
  gate until the map and a real test move together.
- **MCP tools**: every tool in `mcp/dossier-mcp/tests/golden/tools.json` (64
  at baseline) maps to the golden schema-parity test in the independent MCP
  project.
- **Error envelopes**: every status/code pair in
  `web/src/test/error-envelopes.contract.json` (6 at baseline) maps to the
  backend canonical-envelope contract test.
- **Client exports**: every symbol in `clients/python/src/dossier_client/__init__.py`
  `__all__` (54 at baseline) maps to a client test covering its category
  (errors, client, executor, registry, pagination, plugins, resources, retry,
  transport, packaging).

### New-test justification gate

- PR template checkbox requires each new test to name the behaviour and
  failure mode it protects; snapshot-only, mock-call-only and tautological
  tests are rejected in review.
- `tools/check_test_suite.py` inspects diff-added test functions since the
  branch merge-base and fails when a new test lacks a justification docstring
  or contains a constant/self-comparison tautology. Existing untouched tests
  are not retrofitted (only diff-added tests are gated).
- Evidence-before-deletion per ADR 0023: remove/consolidate a test only after
  per-test coverage overlap, mutation testing, a temporary production break,
  or documented review evidence, in small full-CI batches. Size or count is
  never evidence of waste. High-risk keep-list tests stay until an equivalent
  replacement is green; a flaky high-risk test is quarantined with owner+expiry,
  never silently deleted.

## Deferred / exceptions

Per hub ADR 0002/0023 this records a documented staged ratchet:

- Web (`pnpm run test`, Vitest/axe) and real-backend E2E runtime budgets are
  not measured in this backend baseline; they remain gated by their existing
  CI jobs and keep-list tests.
- Flake rate over 20-30 hosted CI runs is unmeasured in this local baseline;
  revisit when hosted run history exists or flakes appear.
- Mutation floors use a deterministic sampled AST-operator probe (no
  `mutmut`/`cosmic-ray` offline); re-baseline if a full mutation tool is
  adopted. The 4-mutant sample per module is a periodic ratchet, not a per-PR
  runtime gate.
- Critical-module coverage above is focused-target coverage (the same targets
  as the mutation floors), not full-suite module coverage; it is recorded as
  baseline evidence, while the enforced coverage ratchet is changed-line diff
  coverage.
- Revisit triggers: escaped regression traceable to a removed test; runtime or
  flake not improving; full mutation tooling available; new test stack; major
  shared-package release.
