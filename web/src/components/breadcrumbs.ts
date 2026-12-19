import type { BreadcrumbItem } from "@ui";

/**
 * The shared page trails. Pages compose these instead of re-building the same
 * Shows/Show/Season/Episode arrays (and drifting on fallbacks or link targets).
 */

/** Shows -> Show trail for a show detail page. */
export function showTrail(
  show: { id: string; name: string } | null | undefined,
  showId?: string,
): BreadcrumbItem[] {
  const id = show?.id ?? showId;
  return [
    { label: "Shows", to: "/shows" },
    { label: show?.name || "Show", to: id ? `/shows/${id}` : "/shows" },
  ];
}

export interface EpisodeTrailInput {
  showId?: string | null;
  showName?: string | null;
  seasonName?: string | null;
  episodeTitle?: string | null;
  /** Link target for the episode crumb; omitted means the episode is the page. */
  episodeTo?: string | null;
  /** Trailing crumb for a workspace under the episode (e.g. "Identity review"). */
  current?: string;
}

/** Shows -> Show -> Season -> Episode (-> current) trail shared by episode pages. */
export function episodeTrail(input: EpisodeTrailInput): BreadcrumbItem[] {
  const showTo = input.showId ? `/shows/${input.showId}` : "/shows";
  const items: BreadcrumbItem[] = [
    { label: "Shows", to: "/shows" },
    { label: input.showName || "Show", to: showTo },
    { label: input.seasonName || "Needs season", to: showTo },
    {
      label: input.episodeTitle || "Episode",
      ...(input.episodeTo ? { to: input.episodeTo } : {}),
    },
  ];
  if (input.current) items.push({ label: input.current });
  return items;
}
