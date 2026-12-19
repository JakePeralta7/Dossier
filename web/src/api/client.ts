import type { AnalysisJobKind } from "../core/jobKinds";
import { getCsrfToken, setCsrfToken } from "./csrf";
import { ApiError, errorMessage } from "./errors";
import type { ApiPath } from "./paths";
import type {
  ApiErrorBody,
  AuthSession,
  AutoAssignFit,
  AutoAssignRun,
  CarryoverConfirm,
  CarryoverPreview,
  DeriveSeatsOut,
  EditBundle,
  EditRevision,
  EditSession,
  Episode,
  EpisodeDetail,
  EpisodeStats,
  FaceCluster,
  FaceClusterEnrolOut,
  FaceClusters,
  FaceTrack,
  Health,
  IdentitySuggestions,
  Job,
  MatchOverview,
  Model,
  ModelKind,
  OperatorSettings,
  Page,
  Person,
  PersonDetail,
  PersonMatch,
  Ready,
  Resource,
  RollupStats,
  S3AddressingStyle,
  S3ConnectionTest,
  Season,
  SeatOut,
  SeedProposals,
  SettingsS3TestInput,
  SettingsUpdateResult,
  SettingsView,
  SetupStatus,
  Show,
  ShowDetail,
  Source,
  SpeakerAudit,
  SpeakerResolution,
  SpeakerTurn,
  TrainingRun,
  TrainingRunCreate,
  Transcript,
  TurnSpeakerOverride,
  UnattributedTurn,
  Voiceprint,
} from "./types";
import {
  notifyUnauthorized,
  resetUnauthorizedHandler,
  setUnauthorizedHandler,
} from "./unauthorized";
import { uploadForm } from "./upload";

export { ApiError, notifyUnauthorized, setUnauthorizedHandler };

/** Per-request fetch timeout: no central-client call may hang past this (estate default, cf. gateway/Dispatch). */
export const API_FETCH_TIMEOUT_MS = 30_000;

/** The public session probe; it never triggers the unauthorized hook itself. */
export const AUTH_SESSION_PATH = "/api/auth/session";

/** Methods that carry the session CSRF token when one is present. */
const CSRF_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);

/** Clear session-derived client state (used by tests between cases). */
export function resetApiClientState(): void {
  setCsrfToken(null);
  resetUnauthorizedHandler();
}

/**
 * Setup calls that can legitimately run long server-side (the S3 probe,
 * whose boto read timeout alone is 60s, and download-models/complete,
 * which run the inline model download) get a long allowance instead of
 * 30s; the wizard polls status concurrently while they run.
 */
const API_SETUP_TIMEOUT_MS = 600_000;

/** RequestInit plus the per-call timeout override (estate FetchOptions shape). */
interface ClientRequestInit extends RequestInit {
  timeout?: number;
}

function parseBodyText(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

/**
 * Narrow one arbitrary JSON value to the generated save-response shape
 * (`EditRevisionOut`). `request` casts JSON generically, so the one field the
 * editor consumes is checked rather than trusted.
 */
export function parseEditRevision(value: unknown): EditRevision | null {
  if (!value || typeof value !== "object") return null;
  const { revision } = value as Partial<EditRevision>;
  return typeof revision === "number" ? (value as EditRevision) : null;
}

/**
 * The server's one-line detail (or machine code) from a failed response body
 * (`ErrorOut`), or "" when the body is not the canonical envelope.
 */
export function parseApiErrorDetail(value: unknown): string {
  if (!value || typeof value !== "object") return "";
  const body = value as Partial<ApiErrorBody>;
  if (typeof body.detail === "string") return body.detail;
  return typeof body.code === "string" ? body.code : "";
}

async function request<T>(path: ApiPath, init: ClientRequestInit = {}): Promise<T> {
  const { timeout = API_FETCH_TIMEOUT_MS, signal: callerSignal, ...rest } = init;
  const controller = new AbortController();
  const abortFromCaller = () => controller.abort(callerSignal?.reason);
  if (callerSignal?.aborted) {
    controller.abort(callerSignal.reason);
  } else {
    callerSignal?.addEventListener("abort", abortFromCaller, { once: true });
  }
  let timedOut = false;
  const timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeout);

  // One classification for failures at either stage (fetch settlement or
  // body read while the timer is still armed): timeouts and network
  // failures become status-0 ApiErrors carrying the original error as
  // cause; caller cancellations rethrow the caller's reason unchanged.
  // Classification must wrap the body read too (Task 10 lesson): a body
  // that drips past the deadline aborts as timeout, never as success or
  // a generic parse failure.
  function throwClassified(error: unknown): never {
    if (timedOut) {
      throw new ApiError(
        0,
        `Request timed out after ${Math.round(timeout / 1000)}s. Try again.`,
        undefined,
        error,
        "timeout_error",
      );
    }
    if (callerSignal?.aborted) {
      throw error;
    }
    throw new ApiError(0, "The request failed: network error.", undefined, error, "network_error");
  }

  try {
    const method = (rest.method ?? "GET").toUpperCase();
    const csrfToken = CSRF_METHODS.has(method) ? getCsrfToken() : null;
    let response: Response;
    try {
      response = await fetch(path, {
        ...rest,
        // Explicit posture: same-origin cookies carry the OIDC session.
        // "same-origin" is the ambient fetch default made explicit; no
        // ambient credentials are sent cross-origin. Mutating requests add
        // the session CSRF token only when auth minted one; with auth
        // disabled the token stays null and no header is sent.
        credentials: "same-origin",
        headers: {
          Accept: "application/problem+json, application/json",
          ...rest.headers,
          ...(csrfToken ? { "X-CSRF-Token": csrfToken } : {}),
        },
        signal: controller.signal,
      });
    } catch (error) {
      throwClassified(error);
    }

    if (response.status === 401 && path !== AUTH_SESSION_PATH) {
      notifyUnauthorized();
    }

    if (response.status === 204) {
      return undefined as T;
    }

    let text: string;
    try {
      text = await response.text();
    } catch (error) {
      throwClassified(error);
    }
    const body = parseBodyText(text);
    if (!response.ok) {
      throw new ApiError(
        response.status,
        errorMessage(body, `Request failed (${response.status})`),
        body,
      );
    }
    return body as T;
  } finally {
    clearTimeout(timeoutId);
    callerSignal?.removeEventListener("abort", abortFromCaller);
  }
}

function jsonRequest<T>(path: ApiPath, method: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export interface UploadEpisodeInput {
  title?: string;
  seasonId: string;
  files: File[];
  /** Relative paths matching `files`; folder uploads keep their root prefix. */
  paths: string[];
  /** Upload percentage (0–100), fired only when the browser reports a total. */
  onProgress?: (percent: number) => void;
  /** Cancels the upload; the promise rejects with an `AbortError`. */
  signal?: AbortSignal;
}

export interface ListJobsParams {
  episodeId?: string;
  status?: Job["status"];
  kind?: string;
  limit?: number;
  offset?: number;
}

export interface MatchUpsertInput {
  cluster: string;
  person_id?: string | null;
  face_track_id?: string | null;
  confirmed: boolean;
}

export interface CarryoverSelectionInput {
  cluster: string;
  person_id: string;
}

export interface CarryoverConfirmInput {
  attested: boolean;
  selections: CarryoverSelectionInput[];
}

export interface FaceClusterAssignInput {
  person_id?: string | null;
  confirmed: boolean;
}

export interface ListResourcesParams {
  kind?: string;
  includeArchived?: boolean;
  limit?: number;
  offset?: number;
}

export interface CreateResourceInput {
  kind: string;
  name: string;
  metadata?: Record<string, unknown>;
  file: File;
  signal?: AbortSignal;
}

export interface ReplaceResourceInput {
  metadata?: Record<string, unknown>;
  file: File;
  signal?: AbortSignal;
}

export interface UpdateResourceInput {
  name?: string;
  metadata?: Record<string, unknown>;
}

export interface SetupS3Input {
  s3_endpoint_url: string;
  s3_bucket: string;
  s3_region: string;
  s3_addressing_style: S3AddressingStyle;
  /** Blank keeps the stored volume secret; a value replaces it. */
  s3_access_key: string;
  s3_secret_key: string;
  /** Complete only: skip the live S3 probe; model artifacts are still required. */
  force?: boolean;
}

/** A `/readyz` body carries checks even when degraded (HTTP 503). */
function isReadyBody(body: unknown): body is Ready {
  if (!body || typeof body !== "object") return false;
  const record = body as Record<string, unknown>;
  if (record.status !== "ok" && record.status !== "degraded") return false;
  const checks = record.checks;
  if (!checks || typeof checks !== "object") return false;
  const entries = checks as Record<string, unknown>;
  return typeof entries.database === "string" && typeof entries.valkey === "string";
}

function setupRequest<T>(
  path: ApiPath,
  token: string,
  body: unknown,
  timeout?: number,
): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Setup-Token": token },
    body: JSON.stringify(body),
    timeout,
  });
}

/**
 * Job kinds enqueueable from the UI, derived from the registry enqueueFrom
 * flags (single source: core/jobKinds).
 */
export type { AnalysisJobKind };

// Read (GET) methods thread an optional caller signal through to fetch;
// mutations keep their signatures and inherit the composed timeout inside
// request() (gateway/Plogger convention).
export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }),

  // Public auth probe. Always refreshes the in-memory CSRF token from the
  // response (clearing it when auth is disabled or unauthenticated).
  session: async (signal?: AbortSignal): Promise<AuthSession> => {
    const session = await request<AuthSession>(AUTH_SESSION_PATH, { signal });
    setCsrfToken(session.csrf_token);
    return session;
  },
  logout: async (): Promise<void> => {
    await request<void>("/api/auth/logout", { method: "POST" });
    setCsrfToken(null);
  },
  // `/readyz` answers 503 with a checks body when degraded; that payload is
  // meaningful health data, so return it instead of throwing. Bodies without
  // checks (setup incomplete, S3 not configured) still reject.
  readyz: async (signal?: AbortSignal): Promise<Ready> => {
    try {
      return await request<Ready>("/readyz", { signal });
    } catch (err) {
      if (err instanceof ApiError && isReadyBody(err.body)) return err.body;
      throw err;
    }
  },

  // First-run setup wizard. Status needs no token; the POSTs send the
  // X-Setup-Token header. Secret values are write-only over the API.
  setupStatus: (signal?: AbortSignal) => request<SetupStatus>("/setup/status", { signal }),
  s3Settings: (signal?: AbortSignal) => request<SetupStatus>("/api/settings/s3", { signal }),
  operatorSettings: (signal?: AbortSignal) =>
    request<OperatorSettings>("/api/settings/operator", { signal }),
  downloadModels: () =>
    request<SetupStatus>("/api/settings/download-models", {
      method: "POST",
      timeout: API_SETUP_TIMEOUT_MS,
    }),
  testS3Setup: (input: Omit<SetupS3Input, "force">, token: string) =>
    setupRequest<S3ConnectionTest>("/setup/test-s3", token, input, API_SETUP_TIMEOUT_MS),

  // Unified settings API (PostgreSQL-backed). Secrets stay write-only: the
  // view carries configured booleans only and updates omit them unless the
  // operator replaces or explicitly clears one.
  getSettings: (signal?: AbortSignal) => request<SettingsView>("/api/settings", { signal }),
  updateSettings: (revision: number, values: Record<string, unknown>) =>
    jsonRequest<SettingsUpdateResult>("/api/settings", "PUT", { revision, values }),
  testS3Settings: (input: SettingsS3TestInput) =>
    request<S3ConnectionTest>("/api/settings/test-s3", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      timeout: API_SETUP_TIMEOUT_MS,
    }),
  completeSetup: (input: SetupS3Input, token: string) =>
    setupRequest<SetupStatus & { ok: boolean }>(
      "/setup/complete",
      token,
      input,
      API_SETUP_TIMEOUT_MS,
    ),

  listShows: (limit = 100, offset = 0, signal?: AbortSignal) =>
    request<Page<Show>>(`/api/shows?limit=${limit}&offset=${offset}`, { signal }),
  createShow: (name: string, language = "he") =>
    jsonRequest<Show>("/api/shows", "POST", { name, language }),
  getShow: (showId: string, signal?: AbortSignal) =>
    request<ShowDetail>(`/api/shows/${showId}`, { signal }),

  listEpisodes: (showId: string, limit = 100, offset = 0, signal?: AbortSignal) =>
    request<Page<Episode>>(`/api/shows/${showId}/episodes?limit=${limit}&offset=${offset}`, {
      signal,
    }),
  listSeasons: (showId: string, signal?: AbortSignal) =>
    request<Season[]>(`/api/shows/${showId}/seasons`, { signal }),
  createSeason: (showId: string, name: string) =>
    jsonRequest<Season>(`/api/shows/${showId}/seasons`, "POST", { name }),
  renameSeason: (showId: string, seasonId: string, name: string) =>
    jsonRequest<Season>(`/api/shows/${showId}/seasons/${seasonId}`, "PATCH", { name }),
  deleteSeason: (showId: string, seasonId: string) =>
    request<void>(`/api/shows/${showId}/seasons/${seasonId}`, { method: "DELETE" }),
  assignSeason: (episodeId: string, seasonId: string | null) =>
    jsonRequest<EpisodeDetail>(`/api/episodes/${episodeId}/season`, "PATCH", {
      season_id: seasonId,
    }),
  // Operator override of the ingest mic/program-mix classification.
  setSourceKind: (episodeId: string, sourceId: string, kind: "mic" | "mixed") =>
    jsonRequest<Source>(`/api/episodes/${episodeId}/sources/${sourceId}/kind`, "PATCH", {
      kind,
    }),
  uploadEpisode: (showId: string, input: UploadEpisodeInput) => {
    const form = new FormData();
    form.set("season_id", input.seasonId);
    form.set("title", input.title ?? "");
    form.set("paths", JSON.stringify(input.paths));
    for (const file of input.files) {
      form.append("files", file, file.name);
    }
    // XHR (not fetch) so the browser reports upload progress and the
    // caller can abort a multi-GiB transfer instead of waiting it out.
    return uploadForm<EpisodeDetail>({
      path: `/api/shows/${showId}/episodes/upload`,
      form,
      onProgress: input.onProgress,
      signal: input.signal,
    });
  },
  getEpisode: (episodeId: string, signal?: AbortSignal) =>
    request<EpisodeDetail>(`/api/episodes/${episodeId}`, { signal }),
  deleteEpisode: (episodeId: string) =>
    request<void>(`/api/episodes/${episodeId}`, { method: "DELETE" }),
  ingestEpisode: (episodeId: string) =>
    jsonRequest<EpisodeDetail>(`/api/episodes/${episodeId}/ingest`, "POST", {}),
  // Creates (replacing) the episode's browser-editor capability session. The
  // session streams the episode's masters; there is no encode to wait for.
  createEditSession: (episodeId: string) =>
    request<EditSession>(`/api/episodes/${episodeId}/edit/session`, { method: "POST" }),
  listEditRevisions: (episodeId: string, limit = 5, signal?: AbortSignal) =>
    request<Page<EditRevision>>(`/api/episodes/${episodeId}/edit/revisions?limit=${limit}`, {
      signal,
    }),
  // Queues a fresh FilmCraft project build (a new revision on success); this
  // is how the first edit revision is bootstrapped from the UI.
  buildEditProject: (episodeId: string) =>
    request<Job>(`/api/episodes/${episodeId}/edit/build`, { method: "POST" }),

  // The desktop bundle's size before it is downloaded. The capability travels
  // in the header (never the URL): a query string lands in access logs.
  getEditBundle: (episodeId: string, token: string, signal?: AbortSignal) =>
    request<EditBundle>(`/api/episodes/${episodeId}/edit/bundle`, {
      headers: { "X-Dossier-Edit-Token": token },
      signal,
    }),

  mediaUrl: (episodeId: string, sourceId: string): ApiPath =>
    `/api/episodes/${episodeId}/media/${sourceId}`,

  listTracks: (episodeId: string, limit = 500, offset = 0, signal?: AbortSignal) =>
    request<Page<FaceTrack>>(`/api/episodes/${episodeId}/tracks?limit=${limit}&offset=${offset}`, {
      signal,
    }),
  listTurns: (episodeId: string, limit = 500, offset = 0, signal?: AbortSignal) =>
    request<Page<SpeakerTurn>>(`/api/episodes/${episodeId}/turns?limit=${limit}&offset=${offset}`, {
      signal,
    }),
  listSpeakerAudit: (episodeId: string, limit = 500, offset = 0, signal?: AbortSignal) =>
    request<Page<SpeakerAudit>>(
      `/api/episodes/${episodeId}/speaker-audit?limit=${limit}&offset=${offset}`,
      { signal },
    ),
  getEpisodeStats: (episodeId: string, signal?: AbortSignal) =>
    request<EpisodeStats>(`/api/episodes/${episodeId}/stats`, { signal }),
  getSeasonStats: (showId: string, seasonId: string, signal?: AbortSignal) =>
    request<RollupStats>(`/api/shows/${showId}/seasons/${seasonId}/stats`, { signal }),
  getShowStats: (showId: string, signal?: AbortSignal) =>
    request<RollupStats>(`/api/shows/${showId}/stats`, { signal }),
  runSpeakerResolution: (episodeId: string) =>
    request<SpeakerResolution>(`/api/episodes/${episodeId}/speaker-resolution`, { method: "POST" }),
  listUnattributedTurns: (episodeId: string, limit = 500, offset = 0, signal?: AbortSignal) =>
    request<Page<UnattributedTurn>>(
      `/api/episodes/${episodeId}/unattributed-turns?limit=${limit}&offset=${offset}`,
      { signal },
    ),
  assignTurnSpeaker: (episodeId: string, turnId: string, personId: string) =>
    request<TurnSpeakerOverride>(`/api/episodes/${episodeId}/turns/${turnId}/speaker-override`, {
      method: "POST",
      body: JSON.stringify({ person_id: personId }),
    }),
  listAllTracks: async (
    episodeId: string,
    pageSize = 500,
    signal?: AbortSignal,
  ): Promise<FaceTrack[]> => {
    const tracks: FaceTrack[] = [];
    let total = Number.POSITIVE_INFINITY;
    let offset = 0;
    for (;;) {
      const page = await request<Page<FaceTrack>>(
        `/api/episodes/${episodeId}/tracks?limit=${pageSize}&offset=${offset}`,
        { signal },
      );
      if (offset === 0) total = page.total;
      tracks.push(...page.items);
      offset += page.items.length;
      if (page.items.length < pageSize || tracks.length >= total) break;
    }
    return tracks;
  },
  listAllTurns: async (
    episodeId: string,
    pageSize = 500,
    signal?: AbortSignal,
  ): Promise<SpeakerTurn[]> => {
    const turns: SpeakerTurn[] = [];
    let total = Number.POSITIVE_INFINITY;
    let offset = 0;
    for (;;) {
      const page = await request<Page<SpeakerTurn>>(
        `/api/episodes/${episodeId}/turns?limit=${pageSize}&offset=${offset}`,
        { signal },
      );
      if (offset === 0) total = page.total;
      turns.push(...page.items);
      offset += page.items.length;
      if (page.items.length < pageSize || turns.length >= total) break;
    }
    return turns;
  },
  faceThumbUrl: (trackId: string): ApiPath => `/api/face-tracks/${trackId}/thumb`,
  listFaceClusters: (episodeId: string, signal?: AbortSignal) =>
    request<FaceClusters>(`/api/episodes/${episodeId}/face-clusters`, { signal }),
  assignFaceCluster: (episodeId: string, clusterKey: string, input: FaceClusterAssignInput) =>
    jsonRequest<FaceCluster>(
      `/api/episodes/${episodeId}/face-clusters/${encodeURIComponent(clusterKey)}/assign`,
      "POST",
      input,
    ),
  mergeFaceClusters: (episodeId: string, fromKey: string, intoKey: string) =>
    jsonRequest<FaceCluster>(`/api/episodes/${episodeId}/face-clusters/merge`, "POST", {
      from_key: fromKey,
      into_key: intoKey,
    }),
  splitFaceCluster: (episodeId: string, clusterKey: string, trackIds: string[]) =>
    jsonRequest<FaceCluster>(`/api/episodes/${episodeId}/face-clusters/split`, "POST", {
      cluster_key: clusterKey,
      track_ids: trackIds,
    }),
  setFaceTrackExcluded: (episodeId: string, trackId: string, excluded: boolean) =>
    jsonRequest<FaceClusters>(
      `/api/episodes/${episodeId}/face-tracks/${encodeURIComponent(trackId)}/exclude`,
      "POST",
      { excluded },
    ),

  enrolFaceExemplar: (episodeId: string, clusterKey: string, personId: string) =>
    jsonRequest<FaceClusterEnrolOut>(
      `/api/episodes/${episodeId}/face-clusters/${encodeURIComponent(clusterKey)}/enrol`,
      "POST",
      { person_id: personId },
    ),
  getSeedProposals: (episodeId: string, signal?: AbortSignal) =>
    request<SeedProposals>(`/api/episodes/${episodeId}/face-clusters/seed-proposals`, { signal }),
  fitFaceAutoAssign: (episodeId: string) =>
    jsonRequest<AutoAssignFit>(
      `/api/episodes/${episodeId}/face-clusters/auto-assign/fit`,
      "POST",
      {},
    ),
  runFaceAutoAssign: (episodeId: string) =>
    jsonRequest<AutoAssignRun>(`/api/episodes/${episodeId}/face-clusters/auto-assign`, "POST", {}),
  deriveSeats: (episodeId: string) =>
    jsonRequest<DeriveSeatsOut>(`/api/episodes/${episodeId}/seats/derive`, "POST", {}),
  setPersonSeat: (
    personId: string,
    cameraKey: string,
    input: { cx: number; cy: number; confidence: number },
  ) =>
    jsonRequest<SeatOut>(
      `/api/people/${personId}/seats/${encodeURIComponent(cameraKey)}`,
      "PUT",
      input,
    ),
  getTranscript: (episodeId: string, signal?: AbortSignal) =>
    request<Transcript>(`/api/episodes/${episodeId}/transcript`, { signal }),
  captionsUrl: (episodeId: string): ApiPath => `/api/episodes/${episodeId}/captions.srt`,

  listPeople: (showId: string, search = "", limit = 500, signal?: AbortSignal) => {
    const query = new URLSearchParams({ show_id: showId, limit: String(limit) });
    if (search) query.set("search", search);
    return request<Page<Person>>(`/api/people?${query.toString()}`, { signal });
  },
  getPerson: (personId: string, signal?: AbortSignal) =>
    request<PersonDetail>(`/api/people/${personId}`, { signal }),
  createPerson: (input: {
    show_id: string;
    name: string;
    role?: string;
    aliases?: string[];
    consent?: Record<string, unknown>;
  }) => jsonRequest<Person>("/api/people", "POST", input),
  updatePerson: (
    personId: string,
    input: {
      name?: string;
      role?: string;
      aliases?: string[];
      consent?: Record<string, unknown>;
    },
  ) => jsonRequest<Person>(`/api/people/${personId}`, "PATCH", input),
  deletePerson: (personId: string) =>
    request<void>(`/api/people/${personId}`, { method: "DELETE" }),
  listVoiceprints: (personId: string, signal?: AbortSignal) =>
    request<Voiceprint[]>(`/api/people/${personId}/voiceprints`, { signal }),

  listMatches: (episodeId: string, signal?: AbortSignal) =>
    request<MatchOverview[]>(`/api/episodes/${episodeId}/matches`, { signal }),
  getIdentitySuggestions: (episodeId: string, signal?: AbortSignal) =>
    request<IdentitySuggestions>(`/api/episodes/${episodeId}/matches/suggestions`, { signal }),
  mergeClusters: (episodeId: string, fromCluster: string, intoCluster: string) =>
    jsonRequest<{ from_cluster: string; into_cluster: string; moved_turns: number }>(
      `/api/episodes/${episodeId}/clusters/merge`,
      "POST",
      { from_cluster: fromCluster, into_cluster: intoCluster },
    ),
  splitCluster: (episodeId: string, cluster: string, turnIds: string[], newCluster?: string) => {
    const trimmed = newCluster?.trim();
    return jsonRequest<{ cluster: string; moved: number }>(
      `/api/episodes/${episodeId}/matches/${encodeURIComponent(cluster)}/split`,
      "POST",
      trimmed ? { turn_ids: turnIds, new_cluster: trimmed } : { turn_ids: turnIds },
    );
  },
  upsertMatch: (episodeId: string, input: MatchUpsertInput) =>
    jsonRequest<PersonMatch>(`/api/episodes/${episodeId}/match`, "POST", input),
  getCarryoverPreview: (episodeId: string, signal?: AbortSignal) =>
    request<CarryoverPreview>(`/api/episodes/${episodeId}/matches/carryover-preview`, { signal }),
  confirmCarryover: (episodeId: string, input: CarryoverConfirmInput) =>
    jsonRequest<CarryoverConfirm>(
      `/api/episodes/${episodeId}/matches/carryover-confirm`,
      "POST",
      input,
    ),
  enrollVoice: (personId: string, episodeId: string, cluster: string) =>
    jsonRequest<Voiceprint>(`/api/people/${personId}/enroll`, "POST", {
      episode_id: episodeId,
      cluster,
    }),
  exportEpisode: (episodeId: string) =>
    jsonRequest<Job>(`/api/episodes/${episodeId}/export`, "POST", {}),
  exportShowPensieve: (
    showId: string,
    input: { voice_model_id?: string; asd_model_id?: string; include_weights?: boolean } = {},
  ) => jsonRequest<Job>(`/api/shows/${showId}/export/pensieve`, "POST", input),

  listResources: (
    showId: string,
    { kind, includeArchived = false, limit = 100, offset = 0 }: ListResourcesParams = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams();
    if (kind) query.set("kind", kind);
    if (includeArchived) query.set("include_archived", "true");
    query.set("limit", String(limit));
    query.set("offset", String(offset));
    return request<Page<Resource>>(`/api/shows/${showId}/resources?${query.toString()}`, {
      signal,
    });
  },
  createResource: (
    showId: string,
    { kind, name, metadata, file, signal }: CreateResourceInput,
    onProgress?: (percent: number) => void,
  ) => {
    const form = new FormData();
    form.set("kind", kind);
    form.set("name", name);
    if (metadata !== undefined) form.set("metadata", JSON.stringify(metadata));
    form.append("file", file, file.name);
    return uploadForm<Resource>({
      path: `/api/shows/${showId}/resources`,
      form,
      onProgress,
      signal,
    });
  },
  replaceResource: (
    showId: string,
    resourceId: string,
    { metadata, file, signal }: ReplaceResourceInput,
    onProgress?: (percent: number) => void,
  ) => {
    const form = new FormData();
    if (metadata !== undefined) form.set("metadata", JSON.stringify(metadata));
    form.append("file", file, file.name);
    return uploadForm<Resource>({
      path: `/api/shows/${showId}/resources/${resourceId}/replace`,
      form,
      onProgress,
      signal,
    });
  },
  updateResource: (showId: string, resourceId: string, input: UpdateResourceInput) => {
    const body: Record<string, unknown> = {};
    if (input.name !== undefined) body.name = input.name;
    if (input.metadata !== undefined) body.metadata = input.metadata;
    return jsonRequest<Resource>(`/api/shows/${showId}/resources/${resourceId}`, "PATCH", body);
  },
  archiveResource: (showId: string, resourceId: string) =>
    request<Resource>(`/api/shows/${showId}/resources/${resourceId}/archive`, {
      method: "POST",
    }),
  restoreResource: (showId: string, resourceId: string) =>
    request<Resource>(`/api/shows/${showId}/resources/${resourceId}/restore`, {
      method: "POST",
    }),
  resourceFileUrl: (showId: string, resourceId: string): ApiPath =>
    `/api/shows/${showId}/resources/${resourceId}/file`,
  resourceThumbUrl: (showId: string, resourceId: string): ApiPath =>
    `/api/shows/${showId}/resources/${resourceId}/thumb`,

  listJobs: (
    { episodeId, status, kind, limit = 100, offset = 0 }: ListJobsParams = {},
    signal?: AbortSignal,
  ) => {
    const query = new URLSearchParams();
    if (episodeId) query.set("episode_id", episodeId);
    if (status) query.set("status", status);
    if (kind) query.set("kind", kind);
    query.set("limit", String(limit));
    query.set("offset", String(offset));
    return request<Page<Job>>(`/api/jobs?${query.toString()}`, { signal });
  },
  cancelJob: (jobId: string) => jsonRequest<Job>(`/api/jobs/${jobId}/cancel`, "POST", {}),
  enqueueJob: (kind: AnalysisJobKind, episodeId: string, params: Record<string, unknown> = {}) =>
    jsonRequest<Job>("/api/jobs", "POST", {
      kind,
      episode_id: episodeId,
      params,
    }),

  listTrainingRuns: (kind?: ModelKind, limit = 100, offset = 0, signal?: AbortSignal) => {
    const query = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (kind) query.set("kind", kind);
    return request<Page<Model>>(`/api/training/runs?${query.toString()}`, { signal });
  },
  createTrainingRun: (input: TrainingRunCreate) =>
    jsonRequest<TrainingRun>("/api/training/runs", "POST", input),
  getTrainingRun: (runId: string, signal?: AbortSignal) =>
    request<Model>(`/api/training/runs/${runId}`, { signal }),
};
