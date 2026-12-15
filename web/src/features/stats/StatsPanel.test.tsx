import { screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import {
  makeEpisodeStats,
  makePersonStats,
  makeRollupStats,
  makeSeason,
} from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { EpisodeStatsPanel, ShowStatsPanel } from "./StatsPanel";

vi.mock("../../api/client", () => ({
  api: {
    getEpisodeStats: vi.fn(),
    getSeasonStats: vi.fn(),
    getShowStats: vi.fn(),
  },
}));

const getEpisodeStats = vi.mocked(api.getEpisodeStats);
const getSeasonStats = vi.mocked(api.getSeasonStats);
const getShowStats = vi.mocked(api.getShowStats);

describe("EpisodeStatsPanel", () => {
  beforeEach(() => {
    getEpisodeStats.mockReset();
    getSeasonStats.mockReset();
    getShowStats.mockReset();
  });

  it("renders the person table, talk-over pairs and coverage line", async () => {
    getEpisodeStats.mockResolvedValue(
      makeEpisodeStats({
        overlapped_s: 120,
        overlapped_pct_runtime: 20,
        silence_s: 60,
        silence_ratio: 0.1,
        median_response_latency_s: 0.72,
        longest_pause_s: 3.3,
        persons: [
          makePersonStats({
            person_id: "p-ada",
            person_name: "Ada",
            speaking_s: 300,
            speaking_share_pct: 50,
            cleared: false,
            clearance_missing: ["no face"],
            audit: {
              expected_speech_s: 400,
              detected_speech_s: 300,
              detected: true,
              reason: "lost",
            },
          }),
          makePersonStats({
            person_id: "p-ben",
            person_name: "Ben",
            speaking_s: 300,
            speaking_share_pct: 50,
          }),
        ],
        pairwise: [
          {
            person_id: "p-ada",
            person_name: "Ada",
            other_person_id: "p-ben",
            other_person_name: "Ben",
            overlap_s: 120,
            events: 2,
          },
          {
            person_id: "p-ben",
            person_name: "Ben",
            other_person_id: "p-ada",
            other_person_name: "Ada",
            overlap_s: 120,
            events: 1,
          },
        ],
      }),
    );

    render(<EpisodeStatsPanel episodeId="ep-1" />);

    expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Ben").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/5:00 · 50\.0%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Lost").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Not cleared").length).toBeGreaterThan(0);
    expect(screen.getAllByText(/no face/).length).toBeGreaterThan(0);
    // Ordered pair rows dedupe into a single talk-over line.
    expect(screen.getByText(/Ada × Ben: 2:00 overlapped · 3 talk-over events/)).toBeInTheDocument();
    expect(screen.getByText(/Coverage: 100\.0% of segments attributed/)).toBeInTheDocument();
    // Inline upper-bound labels at the point of display, not only in the footnote.
    expect(screen.getByText(/share of attributed speaking \(unions overlap\)/)).toBeInTheDocument();
    expect(
      screen.getAllByText(/Per victim pair · bleed-inflated upper bound/).length,
    ).toBeGreaterThan(0);
    expect(screen.getByText("Overlapped · raw unions")).toBeInTheDocument();
    expect(screen.getByText(/Seconds on raw unions/)).toBeInTheDocument();
    expect(screen.getByText(/Median response/)).toBeInTheDocument();
    // Both the narrow-width card list and the md+ table render the same rows.
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getAllByText("Speaking").length).toBeGreaterThan(0);
    expect(getEpisodeStats).toHaveBeenCalledWith("ep-1", expect.any(AbortSignal));
  });

  it("shows honest zeros with an explanation when there is no attributed speech", async () => {
    getEpisodeStats.mockResolvedValue(
      makeEpisodeStats({
        runtime_s: 600,
        cast_size: 0,
        total_speaking_s: 0,
        speech_s: 0,
        silence_s: 600,
        silence_ratio: 1,
        persons: [],
        coverage: {
          ...makeEpisodeStats().coverage,
          segments_total: 0,
          segments_attributed: 0,
          segments_attributed_pct: 0,
          segment_duration_s: 0,
          segment_duration_attributed_s: 0,
          segment_duration_attributed_pct: 0,
          turns_total: 0,
          turns_attributed: 0,
          turns_attributed_pct: 0,
          transcript_available: false,
          mean_speaker_confidence: null,
        },
      }),
    );

    render(<EpisodeStatsPanel episodeId="ep-empty" />);

    expect(await screen.findByText("No attributed speech yet")).toBeInTheDocument();
    expect(screen.getByText(/0\.0% of segments attributed/)).toBeInTheDocument();
    expect(screen.getByText("Not measured")).toBeInTheDocument();
  });

  it("shows an error note when the read fails", async () => {
    getEpisodeStats.mockRejectedValue(new Error("boom"));

    render(<EpisodeStatsPanel episodeId="ep-1" />);

    await waitFor(() =>
      expect(screen.getByText("Statistics unavailable for this episode.")).toBeInTheDocument(),
    );
  });
});

describe("ShowStatsPanel", () => {
  beforeEach(() => {
    getEpisodeStats.mockReset();
    getSeasonStats.mockReset();
    getShowStats.mockReset();
  });

  it("renders show and season rollups with appearances and cast sizes", async () => {
    const season = makeSeason({ id: "season-1", name: "Season 1" });
    getShowStats.mockResolvedValue(
      makeRollupStats({
        episode_count: 2,
        runtime_s: 1200,
        cast_sizes: [2, 3],
        cast_size_mean: 2.5,
        persons: [
          makePersonStats({
            person_name: "Ada",
            appearances_speaking: 2,
            appearances_visible: 1,
          }),
        ],
      }),
    );
    getSeasonStats.mockResolvedValue(
      makeRollupStats({
        scope: "season",
        season_id: "season-1",
        episode_count: 2,
        persons: [makePersonStats({ person_name: "Ada", appearances_speaking: 2 })],
      }),
    );

    render(<ShowStatsPanel showId="show-1" seasons={[season]} />);

    expect(await screen.findByText("Show statistics")).toBeInTheDocument();
    expect((await screen.findAllByText(/2 speaking · 1 visible/)).length).toBeGreaterThan(0);
    expect(await screen.findByText(/2, 3 \(mean 2\.5\)/)).toBeInTheDocument();
    expect((await screen.findAllByText("Overlapped · raw unions")).length).toBeGreaterThan(0);
    expect(await screen.findByText("Season 1 statistics")).toBeInTheDocument();
    expect(getSeasonStats).toHaveBeenCalledWith("show-1", "season-1", expect.any(AbortSignal));
  });

  it("keeps the show rollup when a season read fails", async () => {
    const season = makeSeason({ id: "season-1", name: "Season 1" });
    getShowStats.mockResolvedValue(makeRollupStats());
    getSeasonStats.mockRejectedValue(new Error("boom"));

    render(<ShowStatsPanel showId="show-1" seasons={[season]} />);

    expect(await screen.findByText("Show statistics")).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.getAllByText("Statistics unavailable.").length).toBeGreaterThan(0),
    );
  });
});
