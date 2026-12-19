import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Episode, Season } from "../../api/types";

export interface ShowPageData {
  show: { id: string; name: string; language: string } | null;
  episodes: Episode[];
  seasons: Season[];
  episodeTotal: number;
  loading: boolean;
  error: unknown;
  load: () => Promise<void>;
}

/** The ShowPage reads (show, episode page, seasons) plus the shared reload. */
export function useShowPageData(id: string): ShowPageData {
  const showQuery = useQuery({
    queryKey: QUERY_KEYS.shows.detail(id),
    queryFn: ({ signal }) => api.getShow(id, signal),
    enabled: Boolean(id),
  });
  const episodesQuery = useQuery({
    queryKey: QUERY_KEYS.shows.episodes(id),
    queryFn: ({ signal }) => api.listEpisodes(id, 100, 0, signal),
    enabled: Boolean(id),
  });
  const seasonsQuery = useQuery({
    queryKey: QUERY_KEYS.shows.seasons(id),
    queryFn: ({ signal }) => api.listSeasons(id, signal),
    enabled: Boolean(id),
  });

  const load = async () => {
    await Promise.all([showQuery.refetch(), episodesQuery.refetch(), seasonsQuery.refetch()]);
  };

  return {
    show: showQuery.data ?? null,
    episodes: episodesQuery.data?.items ?? [],
    seasons: seasonsQuery.data ?? [],
    episodeTotal: episodesQuery.data?.total ?? 0,
    loading: showQuery.isPending || episodesQuery.isPending || seasonsQuery.isPending,
    error: showQuery.error ?? episodesQuery.error ?? seasonsQuery.error,
    load,
  };
}
