// Run with: node --test docker/filmcraft-web/host/host-logic.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  collectImports,
  isProjectSave,
  missingMediaCount,
  parseEpisodeId,
  scrubToken,
  withToken,
} from './host-logic.js';

const PROJECT_JSON = '{"format":"filmcraft.project","schema_version":19,"project":{}}';
const bytesOf = (text) => new TextEncoder().encode(text).buffer;

test('parseEpisodeId requires a UUID', () => {
  assert.equal(parseEpisodeId('').id, null);
  assert.match(parseEpisodeId('').error, /Missing/);
  assert.equal(parseEpisodeId('?episode=nope').id, null);
  assert.match(parseEpisodeId('?episode=nope').error, /UUID/);
  const ok = parseEpisodeId('?episode=11111111-1111-4111-8111-111111111111');
  assert.equal(ok.id, '11111111-1111-4111-8111-111111111111');
  assert.equal(ok.error, null);
  assert.equal(
    parseEpisodeId('?episode=AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA').id,
    'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
  );
});

test('withToken keeps the path and existing query, drops the origin', () => {
  assert.equal(
    withToken('/api/episodes/e/edit/project?browser=1', 'tok'),
    '/api/episodes/e/edit/project?browser=1&token=tok',
  );
  assert.equal(
    withToken('/api/episodes/e/edit/media/a%20b.mp4', 'tok'),
    '/api/episodes/e/edit/media/a%20b.mp4?token=tok',
  );
  assert.equal(
    withToken('https://elsewhere.invalid/api/x', 'tok'),
    '/api/x?token=tok',
  );
});

test('collectImports merges media and resources into one namespace', () => {
  const { imports, conflicts, invalid } = collectImports({
    media: [
      { name: 'a.mp4', url: '/media/a.mp4', kind: 'video' },
      { name: 'b.wav', url: '/media/b.wav', kind: 'audio' },
    ],
    resources: [{ name: 'logo.png', url: '/resources/logo.png', kind: 'image' }],
  });
  assert.deepEqual(conflicts, []);
  assert.equal(invalid, 0);
  assert.deepEqual(
    imports.map((item) => [item.name, item.source]),
    [
      ['a.mp4', 'media'],
      ['b.wav', 'media'],
      ['logo.png', 'resource'],
    ],
  );
});

test('collectImports keeps the first entry and reports a duplicate name', () => {
  const { imports, conflicts } = collectImports({
    media: [{ name: 'shared', url: '/media/shared', kind: 'video' }],
    resources: [{ name: 'shared', url: '/resources/shared', kind: 'image' }],
  });
  assert.deepEqual(conflicts, ['shared']);
  assert.equal(imports.length, 1);
  assert.equal(imports[0].url, '/media/shared');
});

test('collectImports counts malformed entries instead of dropping them silently', () => {
  const { imports, invalid } = collectImports({
    media: [{}, null, { name: 'ok.wav', url: '/media/ok.wav' }, { name: 42, url: '/x' }],
    resources: [{ name: 'no-url' }],
  });
  assert.equal(invalid, 4);
  assert.deepEqual(imports.map((item) => item.name), ['ok.wav']);
});

test('collectImports tolerates an empty or malformed session', () => {
  assert.deepEqual(collectImports(null), { imports: [], conflicts: [], invalid: 0 });
  assert.deepEqual(collectImports({ media: [{}, null] }), {
    imports: [],
    conflicts: [],
    invalid: 2,
  });
});

test('isProjectSave accepts .fcproj names and the extensionless project document', () => {
  // The document opened from /edit/project?browser=1 saves as `project`.
  assert.equal(isProjectSave('project', bytesOf(PROJECT_JSON)), true);
  assert.equal(isProjectSave('My Cut.fcproj', bytesOf('anything')), true);
  // Exports are downloads, never revisions.
  assert.equal(isProjectSave('episode.mp4', bytesOf('\u0000\u0000\u0000\u0018ftyp')) , false);
  assert.equal(isProjectSave('captions.srt', bytesOf('1\n00:00:00,000 --> 00:00:01,000\nhi\n')), false);
  assert.equal(isProjectSave('project', bytesOf('{"format":"something.else"}')), false);
  assert.equal(isProjectSave('project', null), false);
});

test('isProjectSave parses JSON when whitespace or key order moves the prefix', () => {
  assert.equal(
    isProjectSave('project', bytesOf('\n  {"format":"filmcraft.project","schema_version":19}')),
    true,
  );
  assert.equal(
    isProjectSave('project', bytesOf('{"schema_version":19,"format":"filmcraft.project"}')),
    true,
  );
  assert.equal(
    isProjectSave('project', bytesOf('{"schema_version":19,"format":"something.else"}')),
    false,
  );
  // Truncated or non-JSON bodies stay downloads.
  assert.equal(isProjectSave('project', bytesOf('{"format":')), false);
});

test('isProjectSave accepts a Uint8Array as well as an ArrayBuffer', () => {
  assert.equal(isProjectSave('project', new TextEncoder().encode(PROJECT_JSON)), true);
});

test('missingMediaCount handles every shape openProject may report', () => {
  assert.equal(missingMediaCount(null), 0);
  assert.equal(missingMediaCount({ missingMedia: 0 }), 0);
  assert.equal(missingMediaCount({ missingMedia: 3 }), 3);
  assert.equal(missingMediaCount({ missingMedia: ['a', 'b'] }), 2);
  assert.equal(missingMediaCount({ missingMedia: { a: 1, b: 2 } }), 2);
  assert.equal(missingMediaCount({ missingMedia: true }), 1);
  assert.equal(missingMediaCount({ missingMedia: '2 files' }), 1);
});

test('scrubToken removes capability tokens from displayed text', () => {
  assert.equal(
    scrubToken('/api/episodes/e/edit/media/x.mp4?token=abc123: HTTP 401'),
    '/api/episodes/e/edit/media/x.mp4?token=…: HTTP 401',
  );
  assert.equal(scrubToken('no token here'), 'no token here');
});
