import type {
  ApiErrorBody,
  Episode,
  EpisodeDetail,
  FaceTrack,
  Health,
  IdentitySuggestions,
  Job,
  MatchOverview,
  Model,
  ModelKind,
  Page,
  Person,
  PersonDetail,
  PersonMatch,
  Ready,
  Show,
  ShowDetail,
  SpeakerTurn,
  StorageEntry,
  StorageRoot,
  TrainingRun,
  TrainingRunCreate,
  Voiceprint,
} from './types';

export class ApiError extends Error {
  status: number;
  body: unknown;

  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

async function parseBody(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

function errorMessage(body: unknown, fallback: string): string {
  if (body && typeof body === 'object') {
    const record = body as Partial<ApiErrorBody> & Record<string, unknown>;
    // Validation failures carry per-field messages; show those first because
    // `detail` is only the generic summary.
    if (record.fields && typeof record.fields === 'object') {
      const messages = Object.values(record.fields).filter(
        (value): value is string => typeof value === 'string',
      );
      if (messages.length > 0) return messages.join('; ');
    }
    if (typeof record.detail === 'string') return record.detail;
    if (typeof record.message === 'string') return record.message;
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { Accept: 'application/json', ...init.headers },
  });
  const body = await parseBody(response);
  if (!response.ok) {
    throw new ApiError(response.status, errorMessage(body, `Request failed (${response.status})`), body);
  }
  return body as T;
}

function jsonRequest<T>(path: string, method: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export interface CreateEpisodeInput {
  title?: string;
  /** Optional server-side bundle path under the datasets directory or a root. */
  source_path?: string | null;
  /** Read-only media root name; when set, media stays in place. */
  storage_root?: string | null;
}

export interface UploadEpisodeInput {
  title?: string;
  files: File[];
  /** Relative paths matching `files`; folder uploads keep their root prefix. */
  paths: string[];
}

export interface ListJobsParams {
  episodeId?: string;
  status?: Job['status'];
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

/** Job kinds that the episode timeline can enqueue from the UI. */
export type AnalysisJobKind =
  | 'analyze_episode'
  | 'detect_faces'
  | 'diarize_episode'
  | 'embed_voices'
  | 'detect_asd';

export const api = {
  health: () => request<Health>('/health'),
  ready: () => request<Ready>('/ready'),

  listShows: (limit = 100, offset = 0) =>
    request<Page<Show>>(`/api/shows?limit=${limit}&offset=${offset}`),
  createShow: (name: string, language = 'he') =>
    jsonRequest<Show>('/api/shows', 'POST', { name, language }),
  getShow: (showId: string) => request<ShowDetail>(`/api/shows/${showId}`),
  listStorageRoots: () => request<StorageRoot[]>('/api/storage/roots'),
  browseStorageRoot: (name: string, path = '') => {
    const query = new URLSearchParams();
    if (path) query.set('path', path);
    return request<StorageEntry[]>(
      `/api/storage/roots/${encodeURIComponent(name)}/browse?${query.toString()}`,
    );
  },

  listEpisodes: (showId: string, limit = 100, offset = 0) =>
    request<Page<Episode>>(
      `/api/shows/${showId}/episodes?limit=${limit}&offset=${offset}`,
    ),
  createEpisode: (showId: string, input: CreateEpisodeInput) =>
    jsonRequest<EpisodeDetail>(`/api/shows/${showId}/episodes`, 'POST', input),
  uploadEpisode: (showId: string, input: UploadEpisodeInput) => {
    const form = new FormData();
    form.set('title', input.title ?? '');
    form.set('paths', JSON.stringify(input.paths));
    for (const file of input.files) {
      form.append('files', file, file.name);
    }
    return request<EpisodeDetail>(`/api/shows/${showId}/episodes/upload`, {
      method: 'POST',
      body: form,
    });
  },
  getEpisode: (episodeId: string) =>
    request<EpisodeDetail>(`/api/episodes/${episodeId}`),
  ingestEpisode: (episodeId: string, sourcePath?: string | null) =>
    jsonRequest<EpisodeDetail>(`/api/episodes/${episodeId}/ingest`, 'POST', {
      source_path: sourcePath || null,
    }),

  mediaUrl: (episodeId: string, sourceId: string) =>
    `/api/episodes/${episodeId}/media/${sourceId}`,

  listTracks: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<FaceTrack>>(
      `/api/episodes/${episodeId}/tracks?limit=${limit}&offset=${offset}`,
    ),
  listTurns: (episodeId: string, limit = 500, offset = 0) =>
    request<Page<SpeakerTurn>>(
      `/api/episodes/${episodeId}/turns?limit=${limit}&offset=${offset}`,
    ),
  listAllTurns: async (
    episodeId: string,
    pageSize = 500,
  ): Promise<SpeakerTurn[]> => {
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

  listPeople: (showId: string, search = '', limit = 500) => {
    const query = new URLSearchParams({ show_id: showId, limit: String(limit) });
    if (search) query.set('search', search);
    return request<Page<Person>>(`/api/people?${query.toString()}`);
  },
  getPerson: (personId: string) =>
    request<PersonDetail>(`/api/people/${personId}`),
  createPerson: (input: {
    show_id: string;
    name: string;
    role?: string;
    aliases?: string[];
    consent?: Record<string, unknown>;
  }) => jsonRequest<Person>('/api/people', 'POST', input),
  updatePerson: (
    personId: string,
    input: {
      name?: string;
      role?: string;
      aliases?: string[];
      consent?: Record<string, unknown>;
    },
  ) => jsonRequest<Person>(`/api/people/${personId}`, 'PATCH', input),
  listVoiceprints: (personId: string) =>
    request<Voiceprint[]>(`/api/people/${personId}/voiceprints`),

  listMatches: (episodeId: string) =>
    request<MatchOverview[]>(`/api/episodes/${episodeId}/matches`),
  getIdentitySuggestions: (episodeId: string) =>
    request<IdentitySuggestions>(
      `/api/episodes/${episodeId}/matches/suggestions`,
    ),
  mergeClusters: (
    episodeId: string,
    fromCluster: string,
    intoCluster: string,
  ) =>
    jsonRequest<{ from_cluster: string; into_cluster: string; moved_turns: number }>(
      `/api/episodes/${episodeId}/clusters/merge`,
      'POST',
      { from_cluster: fromCluster, into_cluster: intoCluster },
    ),
  upsertMatch: (episodeId: string, input: MatchUpsertInput) =>
    jsonRequest<PersonMatch>(`/api/episodes/${episodeId}/match`, 'POST', input),
  enrollVoice: (personId: string, episodeId: string, cluster: string) =>
    jsonRequest<Voiceprint>(`/api/people/${personId}/enroll`, 'POST', {
      episode_id: episodeId,
      cluster,
    }),
  exportEpisode: (episodeId: string) =>
    jsonRequest<Job>(`/api/episodes/${episodeId}/export`, 'POST', {}),
  exportShowPensieve: (
    showId: string,
    input: { voice_model_id?: string; asd_model_id?: string; include_weights?: boolean } = {},
  ) => jsonRequest<Job>(`/api/shows/${showId}/export/pensieve`, 'POST', input),

  listJobs: ({
    episodeId,
    status,
    kind,
    limit = 100,
    offset = 0,
  }: ListJobsParams = {}) => {
    const query = new URLSearchParams();
    if (episodeId) query.set('episode_id', episodeId);
    if (status) query.set('status', status);
    if (kind) query.set('kind', kind);
    query.set('limit', String(limit));
    query.set('offset', String(offset));
    return request<Page<Job>>(`/api/jobs?${query.toString()}`);
  },
  cancelJob: (jobId: string) =>
    jsonRequest<Job>(`/api/jobs/${jobId}/cancel`, 'POST', {}),
  enqueueJob: (
    kind: AnalysisJobKind,
    episodeId: string,
    params: Record<string, unknown> = {},
  ) =>
    jsonRequest<Job>('/api/jobs', 'POST', {
      kind,
      episode_id: episodeId,
      params,
    }),

  listTrainingRuns: (kind?: ModelKind, limit = 100, offset = 0) => {
    const query = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (kind) query.set('kind', kind);
    return request<Page<Model>>(`/api/training/runs?${query.toString()}`);
  },
  createTrainingRun: (input: TrainingRunCreate) =>
    jsonRequest<TrainingRun>('/api/training/runs', 'POST', input),
  getTrainingRun: (runId: string) =>
    request<Model>(`/api/training/runs/${runId}`),
};
