import { fileURLToPath, URL } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Mirrors `vite.config.ts`: the app defines only the `@ui` alias, so tests use
// the same one (plus relative imports) rather than inventing a second scheme.
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@ui": fileURLToPath(
        new URL("./node_modules/@jakeperalta7/ui-components/src", import.meta.url),
      ),
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    restoreMocks: true,
    clearMocks: true,
  },
});
