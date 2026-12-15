#!/usr/bin/env node
/**
 * Fails when the entry (main) chunk grows past its budget, so code-splitting
 * cannot silently regress. Run `pnpm build` first, then `pnpm check:bundle`.
 * Every emitted JS chunk is reported so lazy-slice payoffs stay visible.
 * The budget is the measured entry chunk plus ~15% headroom (rounded up to
 * the nearest 5 kB per the fleet convention): measured 458.28 kB * 1.15 =
 * 527.02 -> 530 kB (2026-12-15, after Task 9 route lazy-splitting; baseline
 * before the split was 738.29 kB / 800 kB budget); override with
 * MAIN_CHUNK_BUDGET_KB when deliberately re-baselining.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const distDir = join(webRoot, "dist");
const indexHtml = join(distDir, "index.html");
const budgetRaw = process.env.MAIN_CHUNK_BUDGET_KB;
const budgetKb = budgetRaw ? Number(budgetRaw) : 530;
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

function collectJsFiles(dir) {
  if (!existsSync(dir)) return [];
  const files = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...collectJsFiles(path));
    } else if (entry.isFile() && entry.name.endsWith(".js")) {
      files.push(path);
    }
  }
  return files;
}

const chunks = collectJsFiles(join(distDir, "assets"))
  .map((path) => ({
    path,
    relativePath: relative(distDir, path).replaceAll("\\", "/"),
    sizeKb: statSync(path).size / 1000,
  }))
  .sort((a, b) => b.sizeKb - a.sizeKb || a.relativePath.localeCompare(b.relativePath));
const entryRelative = relative(distDir, entryPath).replaceAll("\\", "/");
const sizeKb = statSync(entryPath).size / 1000;

console.log(`Main chunk ${src}: ${sizeKb.toFixed(2)} kB (budget ${budgetKb} kB).`);
console.log(`JS chunks (${chunks.length}):`);
for (const chunk of chunks) {
  const marker = chunk.relativePath === entryRelative ? " (entry)" : "";
  console.log(`  ${chunk.relativePath}: ${chunk.sizeKb.toFixed(2)} kB${marker}`);
}
if (sizeKb > budgetKb) {
  console.error(
    `Bundle check failed: main chunk ${sizeKb.toFixed(2)} kB exceeds budget ${budgetKb} kB. ` +
      "Code-split heavy sections (routes load lazily from core/features.ts descriptors) or re-baseline deliberately.",
  );
  process.exit(1);
}
