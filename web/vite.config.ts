import { fileURLToPath } from "node:url";
import { createHostViteConfig } from "@jakeperalta7/ui-components/tooling/host-vite.mjs";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const webDir = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// Shared host shell (shared-icons + theme-init plugins, peer dedupe, '@ui'
// prefix alias, dist defaults) from the ui-components package tooling;
// Dossier-specific values are the factory parameters below. uiSource and
// nodeModulesDir are passed explicitly because the package is installed
// under node_modules/@jakeperalta7/ui-components: the factory defaults
// assume the legacy submodule layout (../src and ../../node_modules relative
// to the tooling directory). publicDir is a string, so the factory leaves
// Vite's top-level publicDir unset (its 'public' default), which is what the
// explicit 'public' setting resolved to before. react() and tailwindcss()
// return plugin arrays, hence the spreads; Vite flattens plugin arrays.
export default defineConfig(
  createHostViteConfig({
    base: "/ui/",
    iconsDir: webDir("./icons"),
    publicDir: webDir("./public"),
    theme: { storageKey: "ui-components:theme" },
    plugins: [...react(), ...tailwindcss()],
    uiSource: webDir("./node_modules/@jakeperalta7/ui-components/src"),
    nodeModulesDir: webDir("./node_modules"),
  }),
);
