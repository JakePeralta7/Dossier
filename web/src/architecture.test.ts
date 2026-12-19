import { describe, expect, it } from "vitest";

/**
 * One-way layering contract: routes -> pages -> features -> shared.
 *
 * - routes: the composition root (router.tsx, routes.ts, App, AppShell) and
 *   its tests; may import anything below it.
 * - pages: one page module per surface; may import features and shared.
 * - features: feature-local components/hooks; may import shared, never pages.
 * - shared: api/, components/, core/ primitives; never import features/pages.
 *
 * Without this guard the core <-> features <-> pages cycle quietly returns
 * (feature route descriptors imported by core, feature tests importing pages).
 */

const sources = import.meta.glob("./**/*.{ts,tsx}", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

function layerOf(path: string): number {
  if (
    path.startsWith("api/") ||
    path.startsWith("components/") ||
    path.startsWith("core/") ||
    path.startsWith("test/")
  ) {
    return 0;
  }
  if (path.startsWith("features/")) return 1;
  if (path.startsWith("pages/")) return 2;
  return 3;
}

const LAYER_NAMES = ["shared", "features", "pages", "routes"];

function relativeSpecifiers(source: string): string[] {
  const stripped = source
    .replace(/import\s*\(\s*["'][^"']+["']\s*\)/g, "import()")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
  const found = [
    ...stripped.matchAll(/\bfrom\s+["']([^"']+)["']/g),
    ...stripped.matchAll(/\bimport\s+["']([^"']+)["']/g),
  ].map((match) => match[1]);
  return [...new Set(found.filter((specifier) => specifier.startsWith(".")))];
}

function normalize(fromFile: string, specifier: string): string {
  const base = fromFile.slice(0, fromFile.lastIndexOf("/"));
  const parts = `${base}/${specifier}`.split("/");
  const stack: string[] = [];
  for (const part of parts) {
    if (part === "." || part === "") continue;
    if (part === "..") stack.pop();
    else stack.push(part);
  }
  return stack.join("/");
}

describe("module layering", () => {
  it("keeps routes -> pages -> features -> shared one-way", () => {
    const knownPaths = Object.keys(sources).map((file) => file.replace(/^\.\//, ""));
    const isInsideSrc = (target: string) =>
      knownPaths.some(
        (path) => path === target || path.startsWith(`${target}/`) || path.startsWith(`${target}.`),
      );
    const violations: string[] = [];
    for (const [file, source] of Object.entries(sources)) {
      const sourcePath = file.replace(/^\.\//, "");
      // Test-only support modules are cross-cutting harness code, not a
      // product layer; the contract governs shipped modules.
      if (sourcePath.startsWith("test/")) continue;
      const sourceLayer = layerOf(sourcePath);
      for (const specifier of relativeSpecifiers(source)) {
        const targetPath = normalize(sourcePath, specifier.replace(/\?raw$/, ""));
        const extension = /\.(?:css|json)$/.test(targetPath);
        if (extension) continue;
        // Backend sources (contract tests read app/*.py?raw) and other
        // out-of-src targets are outside the web layering.
        if (!isInsideSrc(targetPath)) continue;
        const targetLayer = layerOf(targetPath);
        if (targetLayer > sourceLayer) {
          violations.push(
            `${sourcePath} (${LAYER_NAMES[sourceLayer]}) imports ${specifier} -> ` +
              `${LAYER_NAMES[targetLayer]}`,
          );
        }
      }
    }
    expect(violations).toEqual([]);
  });
});
