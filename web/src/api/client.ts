import type {
  Episode,
  EpisodeDetail,
  Health,
  Page,
  Ready,
  Show,
  ShowDetail,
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
    const record = body as Record<string, unknown>;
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
  /** Optional server-side bundle path under the datasets directory. */
  source_path?: string | null;
}

export interface UploadEpisodeInput {
  title?: string;
  files: File[];
  /** Relative paths matching `files`; folder uploads keep their root prefix. */
  paths: string[];
}

export const api = {
  health: () => request<Health>('/health'),
  ready: () => request<Ready>('/ready'),

  listShows: (limit = 100, offset = 0) =>
    request<Page<Show>>(`/api/shows?limit=${limit}&offset=${offset}`),
  createShow: (name: string, language = 'he') =>
    jsonRequest<Show>('/api/shows', 'POST', { name, language }),
  getShow: (showId: string) => request<ShowDetail>(`/api/shows/${showId}`),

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
};
