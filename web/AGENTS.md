# AGENTS.md

Guidance for AI agents working on the Dossier SPA (`web/`). The nearest
`AGENTS.md` governs; repo-wide conventions live in `../AGENTS.md`.

## This is an independent pnpm project

`web/` owns `package.json`, `pnpm-lock.yaml`, `pnpm-workspace.yaml` and its
Biome/Vite/Vitest/Playwright configuration. Package manager is pnpm `12.21.0`
(pinned in `packageManager`). Do not move workspace ownership to the repo root.
`web/codegen/` is a separate npm project (`package-lock.json`, `npm ci`) pinned
to TypeScript `5.9.3` and `openapi-typescript` `7.13.0`; do not fold it into the
pnpm workspace.

## Commands

Run from `web/` unless noted:

- Install: `pnpm install --frozen-lockfile` (CI and local).
- Dev server: `pnpm run dev`.
- Typecheck: `pnpm run typecheck` (`tsc -b --pretty false`).
- Lint/format: `pnpm run lint` / `pnpm run format` (Biome).
- Unit/component tests: `pnpm run test` (Vitest).
- Mocked responsive E2E: `pnpm run test:e2e:320` after a one-time
  `pnpm exec playwright install chromium`; projects live under `e2e/`.
- Real-backend critical journey (CI gate): from the repo root, after
  `pnpm run build` in `web/` and with a disposable Postgres + reachable
  Valkey (`DOSSIER_VALKEY_URL`), run
  `uv run --no-sync python tools/e2e/run_real_journey.py`. It starts the
  loopback OIDC provider and real API, then runs `pnpm run test:e2e:real`
  (`e2e-real/`, `playwright.real.config.ts`, no API mocks).
- Build: `pnpm run build` (`tsc -b && vite build`, writes `dist/`).
- Bundle budget (after build, as in CI): `pnpm run check:bundle`.
- Shared UI checks: `pnpm run check:tokens`, `check:contrast`, `check:icons`.
- Generated API types: `pnpm run gen:api` / `pnpm run check:api` (local-only;
  needs one-time `npm ci` in `web/codegen/`). CI proves the same freshness
  from the repo root with `uv run python tools/export_openapi.py --check-types`.

CI runs, in order: typecheck, lint, tokens, contrast, icons, test, build,
bundle budget.

## Layout

- `src/` - React components, pages, hooks, API client, and the generated
  `src/api/schema.d.ts` (never hand-edit; regenerate with `gen:api`).
- `src/api/openapi.json` - exported UI OpenAPI snapshot consumed by codegen;
  regenerate with `uv run python tools/export_openapi.py` from the repo root.
- `web/icons/` - pinned git submodule of shared SVGs, served/emitted by a Vite
  plugin (a same-named file in `web/public` wins locally). Update it
  deliberately with `git submodule update --remote web/icons`, then commit the
  new pin; never copy icon sources into `src/`.
- `@jakeperalta7/ui-components` - exact-pinned npm dependency (public registry,
  no install auth) consumed as source: `@ui` aliases to its installed `src`
  in `vite.config.ts`/`vitest.config.ts`, Vite plugins come from its
  `tooling/`, and token/contrast/icon/bundle checks run its `scripts/`.
  Update by bumping the exact pin in `package.json` and committing
  `pnpm-lock.yaml`.
- `e2e/` - mocked Playwright responsive projects; `e2e-real/` - un-mocked
  critical journey against the real API/OIDC/Postgres; `src/test/` - shared Vitest setup and the
  backend `ErrorOut` contract fixture (`error-envelopes.contract.json`); shared
  frontend error-envelope tests consume `@jakeperalta7/ui-components/test/errorEnvelopes`.
- `codegen/` - npm codegen project; see `codegen/` for its pinned toolchain.

## Conventions

- Do not hand-edit generated types or copy shared primitives/tokens from
  `ui-components`; consume the exact-pinned package.
- Keep route state and settings behavior consistent with the API contract and
  the settings UX contract (ADR 0025); the repo-level docs live in
  `../docs/architecture.md` and `../docs/review.md`.
- Tests must not rely on network access; MSW/Vitest fakes cover API calls.
- Long-form product docs belong under `../docs/`, not in `web/README.md`.
