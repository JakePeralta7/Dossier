// Pure helpers for the Dossier host page. Kept free of DOM access so they can
// be unit tested with `node --test host-logic.test.mjs`.

/** An episode id is a UUID; anything else never reaches the API. */
export const EPISODE_ID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * The required `?episode=<uuid>` parameter.
 * @returns {{id: string|null, error: string|null}}
 */
export function parseEpisodeId(search) {
  const value = new URLSearchParams(search).get('episode');
  if (!value) {
    return { id: null, error: 'Missing ?episode=<id>: open this page from an episode in Dossier.' };
  }
  if (!EPISODE_ID_RE.test(value)) {
    return { id: null, error: '?episode must be an episode UUID.' };
  }
  return { id: value.toLowerCase(), error: null };
}

/**
 * Append the capability token to a session URL as a query parameter.
 *
 * Only the path and query survive: the editor is same-origin, and an absolute
 * host would never be trusted. This is the one place a token is placed in a
 * URL, because the wasm fetches media and the project itself and cannot set a
 * header. The nginx proxied locations turn access logging off for that reason.
 */
export function withToken(url, token) {
  const parsed = new URL(url, 'http://same-origin.invalid');
  parsed.searchParams.set('token', token);
  return parsed.pathname + parsed.search;
}

/**
 * The virtual files the project may reference, as one shared `/files/<name>`
 * namespace: media first, then show resources. The session builder guarantees
 * the names are unique across both lists; a duplicate is reported (and the
 * first entry kept) instead of silently overwriting a file.
 *
 * @returns {{imports: Array<{name: string, url: string, kind: string, source: string}>, conflicts: string[]}}
 */
export function collectImports(session) {
  const imports = [];
  const conflicts = [];
  const seen = new Set();
  const lists = [
    ['media', session && session.media],
    ['resource', session && session.resources],
  ];
  for (const [source, list] of lists) {
    for (const item of Array.isArray(list) ? list : []) {
      if (!item || typeof item.name !== 'string' || typeof item.url !== 'string') continue;
      if (seen.has(item.name)) {
        conflicts.push(item.name);
        continue;
      }
      seen.add(item.name);
      imports.push({ name: item.name, url: item.url, kind: item.kind || '', source });
    }
  }
  return { imports, conflicts };
}

/**
 * Whether a `filmcraft:save` payload is the edit project (and so a Dossier
 * revision) rather than a browser download.
 *
 * The project opened from `/api/episodes/<id>/edit/project?browser=1` has the
 * document name `project` - no extension - so the name alone is not enough:
 * the saved bytes are sniffed for the project envelope the API validates.
 * Exports (video, audio, captions, interchange, schema backup) stay downloads.
 */
export function isProjectSave(name, bytes) {
  if (typeof name === 'string' && name.toLowerCase().endsWith('.fcproj')) return true;
  const view =
    bytes instanceof ArrayBuffer
      ? new Uint8Array(bytes)
      : ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : null;
  if (view === null) return false;
  const head = new TextDecoder().decode(view.subarray(0, 64)).trimStart();
  return head.startsWith('{"format":"filmcraft.project"');
}

/** Remove capability tokens from text that is about to be shown in the DOM. */
export function scrubToken(text) {
  // Tokens are URL-safe base64: stop at a separator so the message around the
  // token ("...?token=abc: HTTP 401") survives.
  return String(text).replace(/token=[^&\s"':]+/gi, 'token=…');
}
