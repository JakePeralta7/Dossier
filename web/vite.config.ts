import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { dedupeResolveConfig } from "./ui-components/tooling/dedupe.mjs";
import { sharedIconsPlugin } from "./ui-components/tooling/shared-icons.mjs";
import { themeInitPlugin } from "./ui-components/tooling/theme-init.mjs";

const base = "/ui/";
const iconsDir = fileURLToPath(new URL("./icons", import.meta.url));
const publicDir = fileURLToPath(new URL("./public", import.meta.url));
const uiSource = fileURLToPath(new URL("./ui-components/src", import.meta.url));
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
    // '@ui/...' subpath imports keep resolving into the submodule source).
    alias: [...peerResolve.alias, { find: "@ui", replacement: uiSource }],
  },
  build: { outDir: "dist", sourcemap: false },
});
