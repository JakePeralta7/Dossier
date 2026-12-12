#!/usr/bin/env node
/**
 * Verifies that shared icon names used by src/icons.ts (when present) exist
 * in the `web/icons` submodule, and that only the local favicon lives in
 * `public/`.
 *
 * Run with `npm run check:icons`.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const iconsDir = join(root, 'icons');
const publicDir = join(root, 'public');
const iconsSourcePath = join(root, 'src', 'icons.ts');
const iconsSource = existsSync(iconsSourcePath)
  ? readFileSync(iconsSourcePath, 'utf8')
  : '';

const errors = [];
const onDisk = new Set(
  readdirSync(iconsDir)
    .filter((file) => file.endsWith('.svg'))
    .map((file) => file.slice(0, -4)),
);

for (const match of iconsSource.matchAll(/\bconst\s+\w+\s*=\s*"([^"]+\.svg)"/g)) {
  const name = match[1].slice(0, -4);
  if (!onDisk.has(name)) errors.push(`missing shared icon: ${match[1]}`);
}

function walk(dir) {
  if (!existsSync(dir)) return;
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) {
      walk(path);
    } else if (path.endsWith('.svg') && entry !== 'favicon.svg') {
      errors.push(`local SVG asset is not allowed: ${path.slice(root.length)}`);
    }
  }
}

walk(publicDir);

if (errors.length) {
  console.error('Icon check failed:');
  for (const error of errors) console.error(`  - ${error}`);
  process.exit(1);
}

console.log(`Icon check passed (${onDisk.size} shared icons).`);
