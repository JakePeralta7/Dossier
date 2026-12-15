import { defineConfig } from "@playwright/test";

/**
 * Playwright responsive verification (T74-DO) for the Dossier web app.
 *
 * Two Chromium projects mirror the ui-components pilot naming: a 1280px
 * desktop project and a 320px mobile project (the Wave 4 narrow-width
 * gate). The spec mocks every API response via page.route, so the run
 * needs no backend; the Vite dev server is started by webServer.
 * Screenshots land in test-results/320/ (gitignored evidence, listed in
 * the task report). The SPA is served under the `/ui/` base, so both the
 * webServer URL and the spec routes carry that prefix.
 */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: 0,
  reporter: "list",
  outputDir: "test-results",
  expect: { timeout: 10_000 },
  use: {
    // Port 4187 (not the fleet's usual 4173) so parallel Wave 4 runs in
    // sibling repos never reuse each other's dev server via webServer.
    baseURL: "http://127.0.0.1:4187",
    deviceScaleFactor: 1,
    locale: "en-US",
    timezoneId: "UTC",
    reducedMotion: "reduce",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium-desktop",
      use: { viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 },
    },
    {
      name: "chromium-mobile-320",
      use: {
        viewport: { width: 320, height: 568 },
        deviceScaleFactor: 1,
        hasTouch: true,
        isMobile: true,
      },
    },
  ],
  webServer: {
    command: "pnpm exec vite --port 4187 --strictPort --host 127.0.0.1",
    url: "http://127.0.0.1:4187/ui/",
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
