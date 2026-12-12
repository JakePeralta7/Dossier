import { existsSync, readdirSync, readFileSync } from "node:fs";
import { basename, join } from "node:path";
import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

const base = "/ui/";
const iconsDir = fileURLToPath(new URL("./icons", import.meta.url));
const publicDir = fileURLToPath(new URL("./public", import.meta.url));

function sharedIcons(dir: string): Plugin {
  const svgFiles = () => readdirSync(dir).filter((file) => file.endsWith(".svg"));
  const isLocal = (name: string) => existsSync(join(publicDir, name));
  return {
    name: "shared-icons",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url) return next();
        let pathname: string;
        try {
          pathname = decodeURIComponent(req.url.split("?")[0]);
        } catch {
          return next();
        }
        if (!pathname.startsWith(base) || !pathname.endsWith(".svg")) return next();
        const name = pathname.slice(base.length);
        if (name !== basename(name) || isLocal(name)) return next();
        try {
          res.setHeader("Content-Type", "image/svg+xml");
          res.end(readFileSync(join(dir, name)));
        } catch {
          next();
        }
      });
    },
    generateBundle() {
      for (const file of svgFiles()) {
        if (isLocal(file)) continue;
        this.emitFile({ type: "asset", fileName: file, source: readFileSync(join(dir, file)) });
      }
    },
  };
}

export default defineConfig({
  base,
  plugins: [sharedIcons(iconsDir), react(), tailwindcss()],
  resolve: {
    alias: { "@ui": fileURLToPath(new URL("./ui-components/src", import.meta.url)) },
  },
  build: { outDir: "dist", sourcemap: false },
});
