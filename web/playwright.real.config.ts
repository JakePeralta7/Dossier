import { defineConfig } from "@playwright/test";

/**
 * Real-backend critical journey (CI gate, run through
 * `tools/e2e/run_real_journey.py`).
 *
 * Unlike the mocked local responsive suite in `playwright.config.ts`, this
 * project never intercepts API traffic: the browser talks to the real FastAPI
 * app backed by PostgreSQL and a loopback OIDC provider, and the SPA is the
 * production build served by the app itself. `E2E_BASE_URL` is supplied by the
 * runner (`http://127.0.0.1:<port>`).
 */
const baseURL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:4188";

export default defineConfig({
  testDir: "./e2e-real",
  fullyParallel: false,
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  reporter: [["list"]],
  outputDir: "test-results/real",
  use: {
    baseURL,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium-desktop",
      use: {
        browserName: "chromium",
        viewport: { width: 1280, height: 800 },
      },
    },
  ],
});
