/**
 * Verify that web/src/api/schema.d.ts is what `npm run gen:api` would write.
 *
 * The generator runs exactly as it does for gen:api, but into a temporary
 * directory, so a passing check leaves the working tree untouched.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const web = join(here, '..');
const cli = join(here, 'node_modules', 'openapi-typescript', 'bin', 'cli.js');
const temp = mkdtempSync(join(tmpdir(), 'dossier-api-'));

try {
  const output = join(temp, 'schema.d.ts');
  execFileSync(
    process.execPath,
    [cli, join(web, 'src', 'api', 'openapi.json'), '-o', output],
    { cwd: here, stdio: 'inherit' },
  );
  const generated = readFileSync(output, 'utf8');
  const committed = readFileSync(join(web, 'src', 'api', 'schema.d.ts'), 'utf8');
  if (generated !== committed) {
    console.error('web/src/api/schema.d.ts is stale; run `npm run gen:api` in web/.');
    process.exit(1);
  }
  console.log('web/src/api/schema.d.ts is up to date');
} finally {
  rmSync(temp, { recursive: true, force: true });
}
