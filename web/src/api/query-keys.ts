/**
 * Central TanStack Query key factory (fleet convention, cf. Plogger/Dispatch).
 * Keys are hierarchical so prefix invalidation refreshes every dependent view
 * without refetch loops; every server-state query/mutation uses these keys.
 */
export const QUERY_KEYS = {
  setup: {
    status: () => ["setup", "status"] as const,
    s3: () => ["setup", "s3"] as const,
    operator: () => ["setup", "operator"] as const,
  },
  auth: {
    session: () => ["auth", "session"] as const,
    tokens: () => ["auth", "tokens"] as const,
  },
  settings: {
    view: () => ["settings", "view"] as const,
  },
  readyz: () => ["readyz"] as const,
  dashboard: () => ["dashboard"] as const,

  shows: {
    all: () => ["shows"] as const,
    list: (limit = 100, offset = 0) => ["shows", "list", limit, offset] as const,
    detail: (showId: string) => ["shows", showId] as const,
    episodes: (showId: string, limit = 100, offset = 0) =>
      ["shows", showId, "episodes", limit, offset] as const,
    seasons: (showId: string) => ["shows", showId, "seasons"] as const,
    stats: (showId: string) => ["shows", showId, "stats"] as const,
    seasonStats: (showId: string, seasonId: string) =>
      ["shows", showId, "seasons", seasonId, "stats"] as const,
    resources: (
      showId: string,
      params: {
        kind?: string;
        includeArchived?: boolean;
        limit?: number;
        offset?: number;
      } = {},
    ) =>
      [
        "shows",
        showId,
        "resources",
        params.kind ?? "",
        params.includeArchived ?? false,
        params.limit ?? 100,
        params.offset ?? 0,
      ] as const,
  },

  episodes: {
    all: () => ["episodes"] as const,
    detail: (episodeId: string) => ["episodes", episodeId] as const,
    tracks: (episodeId: string) => ["episodes", episodeId, "tracks"] as const,
    trackPage: (episodeId: string) => ["episodes", episodeId, "tracks", "page"] as const,
    turns: (episodeId: string) => ["episodes", episodeId, "turns"] as const,
    stats: (episodeId: string) => ["episodes", episodeId, "stats"] as const,
    jobs: (episodeId: string) => ["episodes", episodeId, "jobs"] as const,
    transcript: (episodeId: string) => ["episodes", episodeId, "transcript"] as const,
    matches: (episodeId: string) => ["episodes", episodeId, "matches"] as const,
    faceClusters: (episodeId: string) => ["episodes", episodeId, "face-clusters"] as const,
    seedProposals: (episodeId: string) => ["episodes", episodeId, "seed-proposals"] as const,
    carryoverPreview: (episodeId: string) => ["episodes", episodeId, "carryover-preview"] as const,
    identitySuggestions: (episodeId: string) =>
      ["episodes", episodeId, "identity-suggestions"] as const,
    unattributedTurns: (episodeId: string) =>
      ["episodes", episodeId, "unattributed-turns"] as const,
    speakerAudit: (episodeId: string) => ["episodes", episodeId, "speaker-audit"] as const,
  },

  jobs: {
    all: () => ["jobs"] as const,
    list: (params: {
      episodeId?: string;
      status?: string;
      kind?: string;
      limit?: number;
      offset?: number;
    }) =>
      [
        "jobs",
        "list",
        params.episodeId ?? "",
        params.status ?? "",
        params.kind ?? "",
        params.limit ?? 100,
        params.offset ?? 0,
      ] as const,
  },

  people: {
    all: () => ["people"] as const,
    list: (showId: string, search = "", limit = 500) =>
      ["people", "list", showId, search, limit] as const,
    detail: (personId: string) => ["people", "detail", personId] as const,
    voiceprints: (personId: string) => ["people", "detail", personId, "voiceprints"] as const,
  },

  models: {
    all: () => ["models"] as const,
    runs: (kind?: string) => ["models", "runs", kind ?? "all"] as const,
  },
} as const;
