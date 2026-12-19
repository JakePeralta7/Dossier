import { describe, expect, it } from "vitest";
import { makeEpisode, makeSeason } from "../../test/fixtures";
import { groupEpisodesBySeason, unseasonedEpisodes } from "./useEpisodeSearch";

const season7 = makeSeason({ id: "s7", name: "Season 7" });
const season8 = makeSeason({ id: "s8", name: "Season 8" });
const inS7 = makeEpisode({ id: "e1", season_id: "s7" });
const inS8 = makeEpisode({ id: "e2", season_id: "s8" });
const noSeason = makeEpisode({ id: "e3", season_id: null });
const unknownSeason = makeEpisode({ id: "e4", season_id: "gone" });

describe("groupEpisodesBySeason", () => {
  it("groups each episode under its season in season order", () => {
    const groups = groupEpisodesBySeason([inS8, inS7], [season7, season8]);
    expect(groups.map((group) => [group.season.id, group.items.map((item) => item.id)])).toEqual([
      ["s7", ["e1"]],
      ["s8", ["e2"]],
    ]);
  });

  it("leaves episodes without a season out of the groups", () => {
    const groups = groupEpisodesBySeason([noSeason, unknownSeason], [season7]);
    expect(groups).toEqual([{ season: season7, items: [] }]);
  });
});

describe("unseasonedEpisodes", () => {
  it("keeps episodes with no season or an unknown season id", () => {
    expect(
      unseasonedEpisodes([inS7, noSeason, unknownSeason], [season7]).map((episode) => episode.id),
    ).toEqual(["e3", "e4"]);
  });
});
