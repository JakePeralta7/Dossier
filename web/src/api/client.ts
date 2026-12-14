import { ApiError, errorMessage } from "./errors";
import type {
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
import { uploadForm } from "./upload";

export { ApiError };

async function parseBody(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { Accept: "application/json", ...init.headers },
  });
  const body = await parseBody(response);
  if (!response.ok) {
    throw new ApiError(
      response.status,
      errorMessage(body, `Request failed (${response.status})`),
      body,
    );
  }
  return body as T;
}

function jsonRequest<T>(path: string, method: string, body: unknown): Promise<T> {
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

function setupRequest<T>(path: string, token: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Setup-Token": token },
    body: JSON.stringify(body),
  });
}

/** Job kinds the episode timelines can enqueue from the UI. */
export type AnalysisJobKind =
  | "analyze_episode"
  | "detect_faces"
  | "diarize_episode"
  | "embed_voices"
  | "detect_asd"
  | "transcribe"
  | "filmcraft_render"
  | "filmcraft_export";

export const api = {
  health: () => request<Health>("/health"),
  // `/readyz` answers 503 with a checks body when degraded; that payload is
  // meaningful health data, so return it instead of throwing. Bodies without
  // checks (setup incomplete, S3 not configured) still reject.
  readyz: async (): Promise<Ready> => {
    try {
      return await request<Ready>("/readyz");
    } catch (err) {
      if (err instanceof ApiError && isReadyBody(err.body)) return err.body;
      throw err;
    }
  },

  // First-run setup wizard. Status needs no token; the POSTs send the
  // X-Setup-Token header. Secret values are write-only over the API.
  setupStatus: () => request<SetupStatus>("/setup/status"),
  s3Settings: () => request<SetupStatus>("/api/settings/s3"),
  operatorSettings: () => request<OperatorSettings>("/api/settings/operator"),
  downloadModels: () => request<SetupStatus>("/api/settings/download-models", { method: "POST" }),
  testS3Setup: (input: Omit<SetupS3Input, "force">, token: string) =>
    setupRequest<S3ConnectionTest>("/setup/test-s3", token, input),
  completeSetup: (input: SetupS3Input, token: string) =>
    setupRequest<SetupStatus & { ok: boolean }>("/setup/complete", token, input),

  listShows: (limit = 100, offset = 0) =>
    request<Page<Show>>(`/api/shows?limit=${limit}&offset=${offset}`),
  createShow: (name: string, language = "he") =>
    jsonRequest<Show>("/api/shows", "POST", { name, language }),
  getShow: (showId: string) => request<ShowDetail>(`/api/shows/${showId}`),

  listEpisodes: (showId: string, limit = 100, offset = 0) =>
    request<Page<Episode>>(`/api/shows/${showId}/episodes?limit=${limit}&offset=${offset}`),
  listSeasons: (showId: string) => request<Season[]>(`/api/shows/${showId}/seasons`),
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
  getEpisode: (episodeId: string) => request<EpisodeDetail>(`/api/episodes/${episodeId}`),
  deleteEpisode: (episodeId: string) =>
    request<void>(`/api/episodes/${episodeId}`, { method: "DELETE" }),
  ingestEpisode: (episodeId: string) =>
    jsonRequest<EpisodeDetail>(`/api/episodes/${episodeId}/ingest`, "POST", {}),
  // Creates (replacing) the episode's browser-editor capability session. The
  // session streams the episode's masters; there is no encode to wait for.
  createEditSession: (episodeId: string) =>
    request<EditSession>(`/api/episodes/${episodeId}/edit/session`, { method: "POST" }),
  listEditRevisions: (episodeId: string, limit = 5) =>
    request<Page<EditRevision>>(`/api/episodes/${episodeId}/edit/revisions?limit=${limit}`),
  // Queues a fresh FilmCraft project build (a new revision on success); this
  // is how the first edit revision is bootstrapped from the UI.
  buildEditProject: (episodeId: string) =>
    request<Job>(`/api/episodes/${episodeId}/edit/build`, { method: "POST" }),

  // The desktop bundle's size before it is downloaded. The capability travels
  // in the header (never the URL): a query string lands in access logs.
  getEditBundle: (episodeId: string, token: string) =>
    request<EditBundle>(`/api/episodes/${episodeId}/edit/bundle`, {
      headers: { "X-Dossier-Edit-Token": token },
    }),

  mediaUrl: (episodeId: string, sourceId: string) => `/api/episodes/${episodeId}/media/${sourceId}`,

  listTracks: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<FaceTrack>>(`/api/episodes/${episodeId}/tracks?limit=${limit}&offset=${offset}`),
  listTurns: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<SpeakerTurn>>(`/api/episodes/${episodeId}/turns?limit=${limit}&offset=${offset}`),
  listSpeakerAudit: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<SpeakerAudit>>(
      `/api/episodes/${episodeId}/speaker-audit?limit=${limit}&offset=${offset}`,
    ),
  getEpisodeStats: (episodeId: string) => request<EpisodeStats>(`/api/episodes/${episodeId}/stats`),
  getSeasonStats: (showId: string, seasonId: string) =>
    request<RollupStats>(`/api/shows/${showId}/seasons/${seasonId}/stats`),
  getShowStats: (showId: string) => request<RollupStats>(`/api/shows/${showId}/stats`),
  runSpeakerResolution: (episodeId: string) =>
    request<SpeakerResolution>(`/api/episodes/${episodeId}/speaker-resolution`, { method: "POST" }),
  listUnattributedTurns: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<UnattributedTurn>>(
      `/api/episodes/${episodeId}/unattributed-turns?limit=${limit}&offset=${offset}`,
    ),
  assignTurnSpeaker: (episodeId: string, turnId: string, personId: string) =>
    request<TurnSpeakerOverride>(`/api/episodes/${episodeId}/turns/${turnId}/speaker-override`, {
      method: "POST",
      body: JSON.stringify({ person_id: personId }),
    }),
  listAllTracks: async (episodeId: string, pageSize = 500): Promise<FaceTrack[]> => {
    const tracks: FaceTrack[] = [];
    let total = Number.POSITIVE_INFINITY;
    let offset = 0;
    for (;;) {
      const page = await request<Page<FaceTrack>>(
        `/api/episodes/${episodeId}/tracks?limit=${pageSize}&offset=${offset}`,
      );
      if (offset === 0) total = page.total;
      tracks.push(...page.items);
      offset += page.items.length;
      if (page.items.length < pageSize || tracks.length >= total) break;
    }
    return tracks;
  },
  listAllTurns: async (episodeId: string, pageSize = 500): Promise<SpeakerTurn[]> => {
    const turns: SpeakerTurn[] = [];
    let total = Number.POSITIVE_INFINITY;
    let offset = 0;
    for (;;) {
      const page = await request<Page<SpeakerTurn>>(
        `/api/episodes/${episodeId}/turns?limit=${pageSize}&offset=${offset}`,
      );
      if (offset === 0) total = page.total;
      turns.push(...page.items);
      offset += page.items.length;
      if (page.items.length < pageSize || turns.length >= total) break;
    }
    return turns;
  },
  faceThumbUrl: (trackId: string) => `/api/face-tracks/${trackId}/thumb`,
  listFaceClusters: (episodeId: string) =>
    request<FaceClusters>(`/api/episodes/${episodeId}/face-clusters`),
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
  getSeedProposals: (episodeId: string) =>
    request<SeedProposals>(`/api/episodes/${episodeId}/face-clusters/seed-proposals`),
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
  getTranscript: (episodeId: string) =>
    request<Transcript>(`/api/episodes/${episodeId}/transcript`),
  captionsUrl: (episodeId: string) => `/api/episodes/${episodeId}/captions.srt`,

  listPeople: (showId: string, search = "", limit = 500) => {
    const query = new URLSearchParams({ show_id: showId, limit: String(limit) });
    if (search) query.set("search", search);
    return request<Page<Person>>(`/api/people?${query.toString()}`);
  },
  getPerson: (personId: string) => request<PersonDetail>(`/api/people/${personId}`),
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
  listVoiceprints: (personId: string) =>
    request<Voiceprint[]>(`/api/people/${personId}/voiceprints`),

  listMatches: (episodeId: string) =>
    request<MatchOverview[]>(`/api/episodes/${episodeId}/matches`),
  getIdentitySuggestions: (episodeId: string) =>
    request<IdentitySuggestions>(`/api/episodes/${episodeId}/matches/suggestions`),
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
  getCarryoverPreview: (episodeId: string) =>
    request<CarryoverPreview>(`/api/episodes/${episodeId}/matches/carryover-preview`),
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
  ) => {
    const query = new URLSearchParams();
    if (kind) query.set("kind", kind);
    if (includeArchived) query.set("include_archived", "true");
    query.set("limit", String(limit));
    query.set("offset", String(offset));
    return request<Page<Resource>>(`/api/shows/${showId}/resources?${query.toString()}`);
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
  resourceFileUrl: (showId: string, resourceId: string) =>
    `/api/shows/${showId}/resources/${resourceId}/file`,
  resourceThumbUrl: (showId: string, resourceId: string) =>
    `/api/shows/${showId}/resources/${resourceId}/thumb`,

  listJobs: ({ episodeId, status, kind, limit = 100, offset = 0 }: ListJobsParams = {}) => {
    const query = new URLSearchParams();
    if (episodeId) query.set("episode_id", episodeId);
    if (status) query.set("status", status);
    if (kind) query.set("kind", kind);
    query.set("limit", String(limit));
    query.set("offset", String(offset));
    return request<Page<Job>>(`/api/jobs?${query.toString()}`);
  },
  cancelJob: (jobId: string) => jsonRequest<Job>(`/api/jobs/${jobId}/cancel`, "POST", {}),
  enqueueJob: (kind: AnalysisJobKind, episodeId: string, params: Record<string, unknown> = {}) =>
    jsonRequest<Job>("/api/jobs", "POST", {
      kind,
      episode_id: episodeId,
      params,
    }),

  listTrainingRuns: (kind?: ModelKind, limit = 100, offset = 0) => {
    const query = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (kind) query.set("kind", kind);
    return request<Page<Model>>(`/api/training/runs?${query.toString()}`);
  },
  createTrainingRun: (input: TrainingRunCreate) =>
    jsonRequest<TrainingRun>("/api/training/runs", "POST", input),
  getTrainingRun: (runId: string) => request<Model>(`/api/training/runs/${runId}`),
};
