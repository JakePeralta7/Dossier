import { describe, expect, it } from "vitest";
import { episodeTrail, showTrail } from "./breadcrumbs";

describe("showTrail", () => {
  it("links Shows and the loaded show name", () => {
    expect(showTrail({ id: "show-1", name: "Sirens" })).toEqual([
      { label: "Shows", to: "/shows" },
      { label: "Sirens", to: "/shows/show-1" },
    ]);
  });

  it("falls back to the generic Show crumb without data", () => {
    expect(showTrail(null)).toEqual([
      { label: "Shows", to: "/shows" },
      { label: "Show", to: "/shows" },
    ]);
  });
});

describe("episodeTrail", () => {
  it("builds the full Shows/Show/Season/Episode/current trail", () => {
    expect(
      episodeTrail({
        showId: "show-1",
        showName: "Sirens",
        seasonName: "Season 2",
        episodeTitle: "Pilot",
        episodeTo: "/episodes/ep-1",
        current: "Identity review",
      }),
    ).toEqual([
      { label: "Shows", to: "/shows" },
      { label: "Sirens", to: "/shows/show-1" },
      { label: "Season 2", to: "/shows/show-1" },
      { label: "Pilot", to: "/episodes/ep-1" },
      { label: "Identity review" },
    ]);
  });

  it("keeps the episode crumb unlinked when the episode is the page", () => {
    const items = episodeTrail({
      showId: "show-1",
      showName: "Sirens",
      seasonName: "Season 2",
      episodeTitle: "Pilot",
    });
    expect(items.at(-1)).toEqual({ label: "Pilot" });
    expect(items).toHaveLength(4);
  });

  it("uses the placeholder labels and /shows fallbacks without data", () => {
    expect(episodeTrail({ current: "Editor" })).toEqual([
      { label: "Shows", to: "/shows" },
      { label: "Show", to: "/shows" },
      { label: "Needs season", to: "/shows" },
      { label: "Episode" },
      { label: "Editor" },
    ]);
  });
});
