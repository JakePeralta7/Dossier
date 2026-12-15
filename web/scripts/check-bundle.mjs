#!/usr/bin/env node
/**
 * Fails when the entry (main) chunk grows past its budget, so code-splitting
 * cannot silently regress. Run `pnpm build` first, then `pnpm check:bundle`.
 * The budget is the measured entry chunk plus ~15% headroom (rounded up to
 * the nearest 5 kB per the fleet convention): measured 693.56 kB * 1.15 =
 * 797.59 -> 800 kB (2026-12-15, DT7 TanStack Query adoption included);
 * override with MAIN_CHUNK_BUDGET_KB when deliberately re-baselining.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const distDir = join(webRoot, "dist");
const indexHtml = join(distDir, "index.html");
const budgetRaw = process.env.MAIN_CHUNK_BUDGET_KB;
const budgetKb = budgetRaw ? Number(budgetRaw) : 800;
if (!Number.isFinite(budgetKb) || budgetKb <= 0) {
  console.error(
    `Bundle check failed: MAIN_CHUNK_BUDGET_KB must be a positive number, got ${JSON.stringify(budgetRaw)}.`,
  );
  process.exit(1);
}

if (!existsSync(indexHtml)) {
  console.error("Bundle check failed: dist/index.html not found. Run `pnpm build` first.");
  process.exit(1);
}

const html = readFileSync(indexHtml, "utf8");
const scriptTags = html.match(/<script[^>]*>/g) ?? [];
const entryTag = scriptTags.find((tag) => tag.includes('type="module"') && tag.includes(".js"));
const src = entryTag?.match(/src="([^"]+)"/)?.[1];

if (!src) {
  console.error("Bundle check failed: no module entry script found in dist/index.html.");
  process.exit(1);
}

// Dossier builds with base "/ui/", so the entry src is "/ui/assets/..."
// while the file on disk is dist/assets/...; strip the base prefix.
const entryPath = join(distDir, src.replace(/^\//, "").replace(/^ui\//, ""));
if (!existsSync(entryPath)) {
  console.error(`Bundle check failed: entry chunk ${src} does not exist on disk.`);
  process.exit(1);
}

const sizeKb = statSync(entryPath).size / 1000;
console.log(`Main chunk ${src}: ${sizeKb.toFixed(2)} kB (budget ${budgetKb} kB).`);
if (sizeKb > budgetKb) {
  console.error(
    `Bundle check failed: main chunk ${sizeKb.toFixed(2)} kB exceeds budget ${budgetKb} kB. ` +
      "Code-split heavy sections (the editor route is already lazy in src/router.tsx) or re-baseline deliberately.",
  );
  process.exit(1);
}
