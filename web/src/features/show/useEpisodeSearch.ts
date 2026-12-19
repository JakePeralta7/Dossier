import { useState } from "react";
import type { Episode, Season } from "../../api/types";

export interface SeasonGroup {
  season: Season;
  items: Episode[];
}

export interface EpisodeSearch {
  search: string;
  setSearch: (value: string) => void;
  searchTerm: string;
  visibleEpisodes: Episode[];
  seasonGroups: SeasonGroup[];
  unseasonedEpisodes: Episode[];
}

/** Group episodes under their season; episodes with an unknown season id are left out. */
export function groupEpisodesBySeason(
  episodes: readonly Episode[],
  seasons: readonly Season[],
): SeasonGroup[] {
  const knownSeasonIds = new Set(seasons.map((season) => season.id));
  return seasons.map((season) => ({
    season,
    items: episodes.filter(
      (episode) => episode.season_id === season.id && knownSeasonIds.has(episode.season_id),
    ),
  }));
}

/** Episodes whose season is missing or unknown. */
export function unseasonedEpisodes(
  episodes: readonly Episode[],
  seasons: readonly Season[],
): Episode[] {
  const knownSeasonIds = new Set(seasons.map((season) => season.id));
  return episodes.filter((episode) => !episode.season_id || !knownSeasonIds.has(episode.season_id));
}

/**
 * ShowPage's client-side episode search: the already-fetched first page is
 * filtered by title, with no new endpoint and no refetch per keystroke.
 */
export function useEpisodeSearch(
  episodes: readonly Episode[],
  seasons: readonly Season[],
): EpisodeSearch {
  const [search, setSearch] = useState("");
  const searchTerm = search.trim().toLocaleLowerCase();
  const visibleEpisodes = searchTerm
    ? episodes.filter((episode) => episode.title.toLocaleLowerCase().includes(searchTerm))
    : [...episodes];
  return {
    search,
    setSearch,
    searchTerm,
    visibleEpisodes,
    seasonGroups: groupEpisodesBySeason(visibleEpisodes, seasons),
    unseasonedEpisodes: unseasonedEpisodes(visibleEpisodes, seasons),
  };
}
