import { createHostPlaywrightConfig } from "@jakeperalta7/ui-components/tooling/playwright.mjs";
import { defineConfig } from "@playwright/test";

/**
 * Playwright responsive verification (T74-DO) for the Dossier web app.
 *
 * The shared factory supplies the fleet config shell: ./e2e test dir, list
 * reporter, test-results output, the locale/timezone/reduced-motion/trace/
 * screenshot use block, the chromium-desktop (1280x800) and
 * chromium-mobile-320 (320x568, touch) projects, and the webServer block.
 * Dossier-specific values stay here: port 4187 (not the fleet's usual 4173)
 * so parallel Wave 4 runs in sibling repos never reuse each other's dev
 * server, and the /ui/ base path the SPA is served under (spec routes carry
 * the same prefix). The spec mocks every API response via page.route, so the
 * run needs no backend. Screenshots land in test-results/320/ (gitignored
 * evidence).
 */
export default defineConfig(
  createHostPlaywrightConfig({
    port: 4187,
    basePath: "/ui/",
    webServer: {
      command: "pnpm exec vite --port 4187 --strictPort --host 127.0.0.1",
    },
  }),
);
