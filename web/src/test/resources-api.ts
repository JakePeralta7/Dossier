import { HttpResponse, http } from "msw";
import { vi } from "vitest";
import type { Episode, Resource, Season, ShowDetail } from "../api/types";
import { makeEpisode, makeResource, makeSeason, makeShow, NEW_EPISODE_ID } from "./fixtures";
import { server } from "./server";

const MIME_BY_EXTENSION: Record<string, string> = {
  ".ttf": "font/ttf",
  ".otf": "font/otf",
  ".ttc": "font/collection",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".mp4": "video/mp4",
  ".mov": "video/quicktime",
  ".webm": "video/webm",
  ".wav": "audio/wav",
  ".flac": "audio/flac",
  ".mp3": "audio/mpeg",
  ".ogg": "audio/ogg",
  ".m4a": "audio/mp4",
  ".aif": "audio/aiff",
  ".aiff": "audio/aiff",
  ".opus": "audio/opus",
};

function mimeFor(filename: string): string {
  const index = filename.lastIndexOf(".");
  const extension = index === -1 ? "" : filename.slice(index).toLowerCase();
  return MIME_BY_EXTENSION[extension] ?? "application/octet-stream";
}

function uploadedFile(value: FormDataEntryValue | null): {
  name: string;
  size: number;
  type: string;
} | null {
  if (!value || typeof value === "string") return null;
  return { name: value.name, size: value.size, type: value.type };
}

function parseMetadata(value: FormDataEntryValue | null): Record<string, unknown> {
  if (typeof value !== "string" || !value) return {};
  try {
    const parsed = JSON.parse(value) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

// Error details here are neutral mock strings: the exact backend wording is
// owned by the backend API tests, and web tests assert that an error surfaced
// (alert role), not this copy.
function errorResponse(status: number, code: string, detail: string) {
  return HttpResponse.json(
    { type: "about:blank", title: detail, status, detail, code, instance: "/api" },
    { status },
  );
}

export interface ResourcesApiState {
  resources: Resource[];
  /** Query strings the panel sent to the list endpoint, oldest first. */
  listRequests: URLSearchParams[];
  updates: number;
  archives: number;
  restores: number;
  /** Prepend a resource the way a successful upload would. */
  add(resource: Resource): void;
  /** Archive `resourceId` and prepend the replacement the server returns. */
  replace(resourceId: string, next: Resource): void;
}

/**
 * Serve every resource endpoint with an in-memory catalog. Tests can mutate
 * `state.resources` directly (or through `add`/`replace`) to model the server
 * after an upload that a mocked XHR answered.
 */
export function serveResourcesApi({
  resources = [],
}: {
  resources?: Resource[];
} = {}): ResourcesApiState {
  let counter = 0;
  const nextId = () => `77777777-7777-4777-8777-${String(counter++).padStart(12, "0")}`;
  const state: ResourcesApiState = {
    resources: [...resources],
    listRequests: [],
    updates: 0,
    archives: 0,
    restores: 0,
    add(resource) {
      state.resources = [resource, ...state.resources];
    },
    replace(resourceId, next) {
      const old = state.resources.find((resource) => resource.id === resourceId);
      if (old) old.archived_at = "2026-02-01T00:00:00Z";
      state.resources = [next, ...state.resources];
    },
  };

  const find = (id: string | readonly string[] | undefined) =>
    state.resources.find((resource) => resource.id === String(id));

  server.use(
    http.get("/api/shows/:showId/resources", ({ request }) => {
      const url = new URL(request.url);
      state.listRequests.push(url.searchParams);
      const kind = url.searchParams.get("kind");
      const includeArchived = url.searchParams.get("include_archived") === "true";
      const limit = Number(url.searchParams.get("limit") ?? 100);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const filtered = state.resources.filter(
        (resource) =>
          (kind ? resource.kind === kind : true) && (includeArchived || !resource.archived_at),
      );
      return HttpResponse.json({
        items: filtered.slice(offset, offset + limit),
        total: filtered.length,
        limit,
        offset,
      });
    }),
    http.post("/api/shows/:showId/resources", async ({ request }) => {
      const form = await request.formData();
      const kind = String(form.get("kind") ?? "");
      const name = String(form.get("name") ?? "");
      const existing = state.resources.find(
        (resource) => resource.kind === kind && resource.name === name && !resource.archived_at,
      );
      if (existing) {
        return errorResponse(409, "ConflictError", "already exists");
      }
      const file = uploadedFile(form.get("file"));
      const created = makeResource({
        id: nextId(),
        kind,
        name,
        filename: file?.name ?? "upload",
        mime: file ? file.type || mimeFor(file.name) : "application/octet-stream",
        size_bytes: file?.size ?? 0,
        metadata: parseMetadata(form.get("metadata")),
      });
      state.resources = [created, ...state.resources];
      return HttpResponse.json(created, { status: 201 });
    }),
    http.patch("/api/shows/:showId/resources/:resourceId", async ({ params, request }) => {
      const row = find(params.resourceId);
      if (!row) return errorResponse(404, "NotFoundError", "resource not found");
      const body = (await request.json()) as {
        name?: string | null;
        metadata?: Record<string, unknown> | null;
      };
      if (body.name != null) {
        const collision = state.resources.find(
          (resource) =>
            resource.id !== row.id &&
            resource.kind === row.kind &&
            resource.name === body.name &&
            !resource.archived_at,
        );
        if (collision) {
          return errorResponse(409, "ConflictError", "already exists");
        }
        row.name = body.name;
      }
      if (body.metadata != null) row.metadata = body.metadata;
      state.updates += 1;
      return HttpResponse.json(row);
    }),
    http.post("/api/shows/:showId/resources/:resourceId/replace", async ({ params, request }) => {
      const old = find(params.resourceId);
      if (!old) return errorResponse(404, "NotFoundError", "resource not found");
      if (old.archived_at) {
        return errorResponse(409, "ConflictError", "already archived");
      }
      const form = await request.formData();
      const file = uploadedFile(form.get("file"));
      const metadata = form.get("metadata");
      old.archived_at = "2026-02-01T00:00:00Z";
      const created = makeResource({
        id: nextId(),
        kind: old.kind,
        name: old.name,
        filename: file?.name ?? old.filename,
        mime: file ? file.type || mimeFor(file.name) : old.mime,
        size_bytes: file?.size ?? 0,
        metadata: metadata === null ? old.metadata : parseMetadata(metadata),
      });
      state.resources = [created, ...state.resources];
      return HttpResponse.json(created, { status: 201 });
    }),
    http.post("/api/shows/:showId/resources/:resourceId/archive", ({ params }) => {
      const row = find(params.resourceId);
      if (!row) return errorResponse(404, "NotFoundError", "resource not found");
      if (!row.archived_at) {
        row.archived_at = "2026-02-01T00:00:00Z";
        state.archives += 1;
      }
      return HttpResponse.json(row);
    }),
    http.post("/api/shows/:showId/resources/:resourceId/restore", ({ params }) => {
      const row = find(params.resourceId);
      if (!row) return errorResponse(404, "NotFoundError", "resource not found");
      if (row.archived_at) {
        const collision = state.resources.find(
          (resource) =>
            resource.id !== row.id &&
            resource.kind === row.kind &&
            resource.name === row.name &&
            !resource.archived_at,
        );
        if (collision) {
          return errorResponse(409, "ConflictError", "already exists");
        }
        row.archived_at = null;
        state.restores += 1;
      }
      return HttpResponse.json(row);
    }),
  );

  return state;
}

export interface EpisodeUploadRecord {
  season_id: string | null;
  title: string | null;
}

export interface ShowApiState extends ResourcesApiState {
  seasons: Season[];
  episodes: Episode[];
  uploads: EpisodeUploadRecord[];
  seasonCreations: string[];
  seasonRenames: Array<{ seasonId: string; name: string }>;
  seasonDeletes: string[];
  requestOrder: string[];
}

/** Serve a whole ShowPage: show, episode list, seasons, upload and resources. */
export function serveShowResourcesApi({
  resources = [],
  episodes = [makeEpisode()],
  show = makeShow(),
  seasons = [],
  uploadFails = false,
  uploadFailsOnce = false,
  duplicateUpload = false,
}: {
  resources?: Resource[];
  episodes?: Episode[];
  show?: ShowDetail;
  seasons?: Season[];
  uploadFails?: boolean;
  uploadFailsOnce?: boolean;
  duplicateUpload?: boolean;
} = {}): ShowApiState {
  const base = serveResourcesApi({ resources });
  const seasonList: Season[] = seasons.map((season) => ({ ...season }));
  let seasonCounter = 0;
  const state = base as ShowApiState;
  state.seasons = seasonList;
  state.episodes = episodes;
  state.uploads = [];
  state.seasonCreations = [];
  state.seasonRenames = [];
  state.seasonDeletes = [];
  state.requestOrder = [];
  const duplicateOf = (name: string, exceptId?: string) =>
    seasonList.find(
      (season) =>
        season.id !== exceptId && season.name.trim().toLowerCase() === name.trim().toLowerCase(),
    );
  let uploadAttempts = 0;
  server.use(
    http.get("/api/shows/:showId", () => HttpResponse.json(show)),
    http.get("/api/shows/:showId/episodes", () =>
      HttpResponse.json({
        items: episodes,
        total: episodes.length,
        limit: 100,
        offset: 0,
      }),
    ),
    http.get("/api/shows/:showId/seasons", () => HttpResponse.json(seasonList)),
    http.post("/api/shows/:showId/seasons", async ({ request }) => {
      const body = (await request.json()) as { name: string };
      state.requestOrder.push("createSeason");
      state.seasonCreations.push(body.name);
      if (duplicateOf(body.name)) {
        return errorResponse(409, "ConflictError", "already exists");
      }
      seasonCounter += 1;
      const created = makeSeason({
        id: `99999999-9999-4999-8999-${String(seasonCounter).padStart(12, "0")}`,
        name: body.name.trim(),
        episode_count: 0,
      });
      seasonList.push(created);
      return HttpResponse.json(created, { status: 201 });
    }),
    http.patch("/api/shows/:showId/seasons/:seasonId", async ({ params, request }) => {
      const body = (await request.json()) as { name: string };
      const seasonId = String(params.seasonId);
      const row = seasonList.find((season) => season.id === seasonId);
      if (!row) return errorResponse(404, "NotFoundError", "season not found");
      if (duplicateOf(body.name, seasonId)) {
        return errorResponse(409, "ConflictError", "already exists");
      }
      row.name = body.name.trim();
      state.seasonRenames.push({ seasonId, name: row.name });
      episodes.forEach((episode) => {
        if (episode.season_id === seasonId) episode.season_name = row.name;
      });
      return HttpResponse.json(row);
    }),
    http.delete("/api/shows/:showId/seasons/:seasonId", ({ params }) => {
      const seasonId = String(params.seasonId);
      const index = seasonList.findIndex((season) => season.id === seasonId);
      if (index === -1) return errorResponse(404, "NotFoundError", "season not found");
      seasonList.splice(index, 1);
      state.seasonDeletes.push(seasonId);
      episodes.forEach((episode) => {
        if (episode.season_id === seasonId) {
          episode.season_id = null;
          episode.season_name = null;
        }
      });
      return new HttpResponse(null, { status: 204 });
    }),
    http.post("/api/shows/:showId/episodes/upload", async ({ request }) => {
      // Parse the multipart text directly: undici's formData() parser
      // rejects jsdom File values in this test environment.
      const rawBody = await request.text();
      const seasonId = /name="season_id"\r\n\r\n([^\r\n]+)/.exec(rawBody)?.[1] ?? null;
      const titleValue = /name="title"\r\n\r\n([^\r\n]*)/.exec(rawBody)?.[1] ?? null;
      state.requestOrder.push("uploadEpisode");
      state.uploads.push({
        season_id: seasonId,
        title: typeof titleValue === "string" ? titleValue : null,
      });
      const shouldFailUpload = uploadFails || (uploadFailsOnce && uploadAttempts === 0);
      uploadAttempts += 1;
      if (shouldFailUpload) {
        return errorResponse(500, "StorageError", "storage unavailable");
      }
      if (duplicateUpload) {
        const existing = episodes[0];
        return HttpResponse.json({ ...existing, already_existed: true }, { status: 201 });
      }
      const season = seasonList.find((row) => row.id === seasonId);
      if (season) season.episode_count += 1;
      const created = makeEpisode({
        id: NEW_EPISODE_ID,
        title: typeof titleValue === "string" && titleValue ? titleValue : "Uploaded episode",
        season_id: seasonId,
        season_name: season?.name ?? null,
      });
      episodes.push(created);
      return HttpResponse.json(created, { status: 201 });
    }),
  );
  return state;
}

export interface MockXhrRecord {
  method: string;
  url: string;
  headers: Record<string, string>;
  body: FormData | null;
  /** Fire an upload progress event with the given byte counts. */
  progress: (loaded: number, total: number) => void;
  /** Answer the request with a status and JSON body. */
  respond: (status: number, body: unknown) => void;
  fail: () => void;
}

export interface MockXhrController {
  records: MockXhrRecord[];
  last: () => MockXhrRecord;
}

/**
 * Replace `XMLHttpRequest` with a controllable fake so upload tests can drive
 * progress and error envelopes. Call `vi.unstubAllGlobals()` afterwards.
 */
export function installMockXhr(): MockXhrController {
  const records: MockXhrRecord[] = [];

  class FakeXhr {
    upload: { onprogress: ((event: ProgressEvent) => void) | null } = {
      onprogress: null,
    };
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    onabort: (() => void) | null = null;
    status = 0;
    responseText = "";
    private record: MockXhrRecord;

    constructor() {
      this.record = {
        method: "",
        url: "",
        headers: {},
        body: null,
        progress: (loaded, total) => {
          this.upload.onprogress?.({
            lengthComputable: true,
            loaded,
            total,
          } as ProgressEvent);
        },
        respond: (status, body) => {
          this.status = status;
          this.responseText = body === null || body === undefined ? "" : JSON.stringify(body);
          this.onload?.();
        },
        fail: () => this.onerror?.(),
      };
      records.push(this.record);
    }

    open(method: string, url: string) {
      this.record.method = method;
      this.record.url = url;
    }

    setRequestHeader(name: string, value: string) {
      this.record.headers[name] = value;
    }

    send(body: FormData) {
      this.record.body = body;
    }

    abort() {
      this.onabort?.();
    }
  }

  vi.stubGlobal("XMLHttpRequest", FakeXhr);
  return {
    records,
    last: () => records[records.length - 1],
  };
}
