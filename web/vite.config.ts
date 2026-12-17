import { fileURLToPath, URL } from "node:url";
import { dedupeResolveConfig } from "@jakeperalta7/ui-components/tooling/dedupe.mjs";
import { sharedIconsPlugin } from "@jakeperalta7/ui-components/tooling/shared-icons.mjs";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
// Relative (not the package specifier) on purpose: theme-init.mjs imports the
// library's TypeScript theme-init source, and Node refuses to strip types for
// files under node_modules. A relative import lets Vite bundle the tooling
// chain (including that .ts module) while loading this config.
import { themeInitPlugin } from "./node_modules/@jakeperalta7/ui-components/tooling/theme-init.mjs";

const base = "/ui/";
const iconsDir = fileURLToPath(new URL("./icons", import.meta.url));
const publicDir = fileURLToPath(new URL("./public", import.meta.url));
const uiSource = fileURLToPath(
  new URL("./node_modules/@jakeperalta7/ui-components/src", import.meta.url),
);
const peerResolve = dedupeResolveConfig(fileURLToPath(new URL("./node_modules", import.meta.url)));

export default defineConfig({
  base,
  plugins: [
    sharedIconsPlugin({ iconsDir, publicDir, base }),
    themeInitPlugin({ storageKey: "ui-components:theme" }),
    react(),
    tailwindcss(),
  ],
  resolve: {
    dedupe: peerResolve.dedupe,
    // Merge the peer-dedupe aliases with the host's @ui alias (prefix form, so
    // '@ui/...' subpath imports keep resolving into the installed package source).
    alias: [...peerResolve.alias, { find: "@ui", replacement: uiSource }],
  },
  build: { outDir: "dist", sourcemap: false },
});
