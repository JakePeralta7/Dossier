// Pure helpers for the TS bridge feature, ported from the former
// host-page script. Kept free of DOM access so they
// can be unit tested. Episode-id parsing is not ported: the route param is
// validated with `isEpisodeUuid` from `web/src/api/format.ts` instead.

export interface ImportItem {
  name: string;
  url: string;
  kind: string;
  source: "media" | "resource";
  /** The master's exact size when the session states one, else null. */
  sizeBytes: number | null;
}

export interface CollectImportsResult {
  imports: ImportItem[];
  conflicts: string[];
  invalid: number;
}

/** The session file lists `collectImports` reads; malformed values are tolerated. */
export interface SessionFileLists {
  media?: unknown;
  resources?: unknown;
}

/**
 * Append the capability token to a session URL as a query parameter.
 *
 * Only the path and query survive: the editor is same-origin, and an absolute
 * host would never be trusted. This is the one place a token is placed in a
 * URL, because the wasm fetches media and the project itself and cannot set a
 * header.
 */
export function withToken(url: string, token: string): string {
  const parsed = new URL(url, "http://same-origin.invalid");
  parsed.searchParams.set("token", token);
  return parsed.pathname + parsed.search;
}

/**
 * The virtual files the project may reference, as one shared `/files/<name>`
 * namespace: media first, then show resources. The session builder guarantees
 * the names are unique across both lists; a duplicate is reported (and the
 * first entry kept) instead of silently overwriting a file. Entries without a
 * string name or url are reported as invalid, never silently dropped.
 */
export function collectImports(session: SessionFileLists | null | undefined): CollectImportsResult {
  const imports: ImportItem[] = [];
  const conflicts: string[] = [];
  const seen = new Set<string>();
  let invalid = 0;
  const lists: [ImportItem["source"], unknown][] = [
    ["media", session && session.media],
    ["resource", session && session.resources],
  ];
  for (const [source, list] of lists) {
    for (const item of Array.isArray(list) ? list : []) {
      const record = item && typeof item === "object" ? (item as Record<string, unknown>) : null;
      if (!record || typeof record.name !== "string" || typeof record.url !== "string") {
        invalid += 1;
        continue;
      }
      if (seen.has(record.name)) {
        conflicts.push(record.name);
        continue;
      }
      seen.add(record.name);
      imports.push({
        name: record.name,
        url: record.url,
        kind: typeof record.kind === "string" ? record.kind : "",
        source,
        sizeBytes:
          typeof record.size_bytes === "number" && record.size_bytes >= 0
            ? record.size_bytes
            : null,
      });
    }
  }
  return { imports, conflicts, invalid };
}

/** Upper bound for parsing a save as JSON; the exact prefix covers the rest. */
const MAX_SNIFF_BYTES = 16 * 1024 * 1024;

/**
 * Whether a `filmcraft:save` payload is the edit project (and so a Dossier
 * revision) rather than a browser download.
 *
 * The project opened from `/api/episodes/<id>/edit/project?browser=1` has the
 * document name `project` - no extension - so the name alone is not enough.
 * The bytes are checked for the project envelope the API validates: the exact
 * compact prefix first (what FilmCraft writes), then a JSON parse when the
 * body starts with `{` but whitespace or key order moved `format` out of the
 * sniff window. Exports (video, audio, captions, interchange, schema backup)
 * stay downloads.
 */
export function isProjectSave(name: unknown, bytes: unknown): boolean {
  if (typeof name === "string" && name.toLowerCase().endsWith(".fcproj")) return true;
  const view =
    bytes instanceof ArrayBuffer
      ? new Uint8Array(bytes)
      : ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : null;
  if (view === null) return false;
  const head = new TextDecoder().decode(view.subarray(0, 64)).trimStart();
  if (head.startsWith('{"format":"filmcraft.project"')) return true;
  if (!head.startsWith("{") || view.byteLength > MAX_SNIFF_BYTES) return false;
  try {
    const parsed = JSON.parse(new TextDecoder().decode(view)) as unknown;
    return (
      Boolean(parsed) &&
      typeof parsed === "object" &&
      (parsed as Record<string, unknown>).format === "filmcraft.project"
    );
  } catch {
    return false;
  }
}

/**
 * Normalize the `missingMedia` field of an `openProject` result: the shipped
 * build reports a number, but an array or truthy value must not be silently
 * treated as zero.
 */
export function missingMediaCount(result: unknown): number {
  const value =
    result && typeof result === "object"
      ? (result as Record<string, unknown>).missingMedia
      : undefined;
  if (typeof value === "number") return value;
  if (Array.isArray(value)) return value.length;
  if (value && typeof value === "object") return Object.keys(value).length || 1;
  return value ? 1 : 0;
}

/**
 * The operator-facing name for a virtual editor file: the minted
 * `ds-{session}-{n}-{stem}` prefix (see `app/services/edit_sessions.py`)
 * stripped, leaving the friendly stem and suffix. Names without that prefix
 * (plain files) are returned unchanged.
 */
export function friendlyEditorFileName(name: string): string {
  return name.replace(/^ds-[^-\s]+-\d+-/, "");
}

/** Remove capability tokens from text that is about to be shown in the DOM. */
export function scrubToken(text: unknown): string {
  // Tokens are URL-safe base64: stop at a separator so the message around the
  // token ("...?token=abc: HTTP 401") survives.
  return String(text).replace(/token=[^&\s"':]+/gi, "token=…");
}

/** A byte count in the operator's language (decimal units, one decimal). */
export function formatBytes(bytes: number): string {
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(bytes / 1_000))} KB`;
}

/** Total bytes a session's media states, or null when any item leaves it out. */
export function totalMediaBytes(media: unknown): number | null {
  if (!Array.isArray(media) || media.length === 0) return null;
  let total = 0;
  for (const item of media) {
    const record = item && typeof item === "object" ? (item as Record<string, unknown>) : null;
    const size = record?.size_bytes;
    if (typeof size !== "number" || !Number.isFinite(size) || size < 0) return null;
    total += size;
  }
  return total;
}

/**
 * The operator notice for an editor session's media: the editor streams the
 * episode's full-resolution masters, so every file downloads in full when it
 * opens and the browser releases them when the tab closes. Null for a session
 * without media (nothing is transferred).
 */
export function mastersNotice(session: { media?: unknown } | null | undefined): string | null {
  const media = session?.media;
  if (!Array.isArray(media) || media.length === 0) return null;
  const count = media.length;
  const total = totalMediaBytes(media);
  const size = total === null ? "" : ` (about ${formatBytes(total)})`;
  return (
    `Full-resolution masters: all ${count} file${count === 1 ? "" : "s"}${size} download ` +
    "when the editor opens, and the browser releases them when the tab closes. " +
    "A large episode needs plenty of free disk in the browser profile."
  );
}
