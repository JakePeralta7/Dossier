import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../../api/client";
import type { Episode } from "../../../api/types";
import { resolveWidgetSlots } from "../../../core/registry";
import {
  makeEpisode,
  makeEpisodeStats,
  makePersonStats,
  makeRollupStats,
} from "../../../test/fixtures";
import { renderWithQuery as render } from "../../../test/query";
import { WRAPPED_SECTION_SLOTS, WrappedStats } from "./WrappedStats";
import {
  buildSummaryText,
  computeSuperlatives,
  formatHumanDuration,
  unorderedPairs,
} from "./wrapped-utils";

vi.mock("../../../api/client", () => ({
  api: {
    getEpisodeStats: vi.fn(),
    listEpisodes: vi.fn(),
  },
}));

const getEpisodeStats = vi.mocked(api.getEpisodeStats);
const listEpisodes = vi.mocked(api.listEpisodes);

function twoPersonEpisode() {
  return makeEpisodeStats({
    runtime_s: 11460,
    speech_s: 9000,
    silence_s: 2460,
    silence_ratio: 0.215,
    overlapped_s: 1432,
    overlapped_pct_runtime: 12.5,
    cast_size: 2,
    persons: [
      makePersonStats({
        person_id: "p-ada",
        person_name: "Ada",
        speaking_s: 5400,
        speaking_share_pct: 60,
        words: 1200,
        words_per_minute: 120,
        longest_monologue_s: 300,
        backchannels: 4,
        interruptions: 1,
      }),
      makePersonStats({
        person_id: "p-ben",
        person_name: "Ben",
        speaking_s: 3600,
        speaking_share_pct: 40,
        words: 1600,
        words_per_minute: 210,
        longest_monologue_s: 120,
        backchannels: 9,
        interruptions: 5,
      }),
    ],
    pairwise: [
      {
        person_id: "p-ada",
        person_name: "Ada",
        other_person_id: "p-ben",
        other_person_name: "Ben",
        overlap_s: 800,
        events: 3,
      },
      {
        person_id: "p-ben",
        person_name: "Ben",
        other_person_id: "p-ada",
        other_person_name: "Ada",
        overlap_s: 800,
        events: 2,
      },
    ],
  });
}

beforeEach(() => {
  getEpisodeStats.mockReset();
  listEpisodes.mockReset();
  HTMLElement.prototype.scrollIntoView = vi.fn();
});

describe("wrapped-utils", () => {
  it("formats durations in human units", () => {
    expect(formatHumanDuration(11460)).toBe("3h 11m");
    expect(formatHumanDuration(3600)).toBe("1h");
    expect(formatHumanDuration(2520)).toBe("42m 0s");
    expect(formatHumanDuration(35)).toBe("35s");
    expect(formatHumanDuration(0)).toBe("0s");
  });

  it("computes tie-safe superlatives", () => {
    const a = makePersonStats({ person_id: "a", person_name: "Ada", speaking_s: 100 });
    const b = makePersonStats({ person_id: "b", person_name: "Ben", speaking_s: 100 });
    const quiet = makePersonStats({
      person_id: "c",
      person_name: "Cid",
      speaking_s: 10,
      backchannels: 0,
      interruptions: 0,
    });
    const entries = computeSuperlatives([a, b, quiet]);
    const talkative = entries.find((e) => e.key === "talkative");
    expect(talkative?.winners.map((w) => w.person_name)).toEqual(["Ada", "Ben"]);
    const backchannel = entries.find((e) => e.key === "backchannel");
    // a and b share the fixture default of 3 backchannels; the zero case is
    // covered by making everyone zero below.
    expect(backchannel?.isZero).toBe(false);
    const allZero = computeSuperlatives([
      makePersonStats({ person_id: "z", person_name: "Zed", speaking_s: 0, backchannels: 0 }),
    ]);
    expect(allZero.find((e) => e.key === "backchannel")?.isZero).toBe(true);
  });

  it("merges directional overlap pairs", () => {
    const pairs = unorderedPairs(twoPersonEpisode().pairwise);
    expect(pairs).toHaveLength(1);
    expect(pairs[0]?.seconds).toBe(800);
    expect(pairs[0]?.events).toBe(5);
  });

  it("builds a plain-text summary with the headline numbers", () => {
    const stats = twoPersonEpisode();
    const text = buildSummaryText({
      scopeLabel: "This episode",
      runtimeS: stats.runtime_s,
      speechS: stats.speech_s,
      silenceS: stats.silence_s,
      overlappedPctRuntime: stats.overlapped_pct_runtime,
      persons: stats.persons,
      coverage: stats.coverage,
    });
    expect(text).toContain("Wrapped");
    expect(text).toContain("3h 11m");
    expect(text).toContain("Most talkative: Ada");
    expect(text).toContain("12.5%");
    expect(text).toContain("fastest Ben at 210/min");
  });

  it("omits a most-talkative winner for an all-zero cast", () => {
    const stats = makeEpisodeStats({
      persons: [
        makePersonStats({
          person_id: "z",
          person_name: "Zed",
          speaking_s: 0,
          words: 0,
          words_per_minute: 0,
          longest_monologue_s: 0,
        }),
      ],
    });
    const text = buildSummaryText({
      scopeLabel: "This episode",
      runtimeS: stats.runtime_s,
      speechS: stats.speech_s,
      silenceS: stats.silence_s,
      overlappedPctRuntime: stats.overlapped_pct_runtime,
      persons: stats.persons,
      coverage: stats.coverage,
    });
    expect(text).not.toContain("Most talkative");
    expect(text).not.toContain("Zed");
  });
});

describe("WrappedStats (episode scope)", () => {
  it("renders every section in full without stepping", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    // Hero settles to human units (sr-only final value is deterministic).
    expect(screen.getAllByText("3h 11m").length).toBeGreaterThan(0);
    expect(screen.getAllByText("The cast").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Superlatives").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Overlap meter").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Coverage & TL;DR").length).toBeGreaterThan(0);
    // Cast rows carry values as text, not color alone.
    expect(screen.getByText(/1h 30m speaking/)).toBeTruthy();
    // Superlative winners.
    expect(screen.getAllByText("Ada").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Ben").length).toBeGreaterThan(0);
    // Overlap caveat small print.
    expect(screen.getAllByText(/upper bound/).length).toBeGreaterThan(0);
    // No face-off step at episode scope.
    expect(screen.queryByText("Episode face-off")).toBeNull();
  });

  it("derives stepper steps from the declared section registry", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    const episodeSections = resolveWidgetSlots(WRAPPED_SECTION_SLOTS, { hasPersons: true });
    expect(episodeSections.map((section) => section.id)).toEqual([
      "hero",
      "cast",
      "superlatives",
      "overlap",
      "coverage",
    ]);
    const sections = screen.getByRole("navigation", { name: "Wrapped sections" });
    const labels = screen
      .getAllByRole("button", { name: /^Go to / })
      .map((button) => button.getAttribute("aria-label"));
    expect(labels).toEqual(episodeSections.map((section) => `Go to ${section.label}`));
    expect(sections.querySelectorAll("button")).toHaveLength(episodeSections.length);
    expect(screen.getByText("Section 1 of 5: The headline")).toBeTruthy();

    // Declared show-only and person-dependent gates drive the same registry.
    expect(
      resolveWidgetSlots(WRAPPED_SECTION_SLOTS, { hasPersons: true, showId: "show-1" }).map(
        (section) => section.id,
      ),
    ).toEqual(["hero", "cast", "superlatives", "overlap", "faceoff", "coverage"]);
    expect(
      resolveWidgetSlots(WRAPPED_SECTION_SLOTS, { hasPersons: false, showId: "show-1" }).map(
        (section) => section.id,
      ),
    ).toEqual(["hero", "overlap", "faceoff", "coverage"]);
    // Empty showId omits face-off exactly like an absent one (truthiness gate).
    expect(
      resolveWidgetSlots(WRAPPED_SECTION_SLOTS, { hasPersons: true, showId: "" }).map(
        (section) => section.id,
      ),
    ).toEqual(["hero", "cast", "superlatives", "overlap", "coverage"]);
  });

  it("declares a11y contracts and keeps labelled progressbar semantics", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    for (const slot of WRAPPED_SECTION_SLOTS) {
      expect(slot.a11y.headingLevel).toBe(3);
      expect(slot.a11y.keyboard).toContain("wrapped-stepper");
      expect(slot.a11y.motion).toBe("respects-reduced-motion");
      expect(["polite", "assertive", "none"]).toContain(slot.a11y.liveRegion);
    }
    expect(WRAPPED_SECTION_SLOTS.find((slot) => slot.id === "faceoff")?.a11y.liveRegion).toBe(
      "assertive",
    );
    expect(WRAPPED_SECTION_SLOTS.find((slot) => slot.id === "hero")?.a11y.liveRegion).toBe("none");

    const overlap = screen.getByRole("progressbar", { name: "Overlapped share of runtime" });
    expect(overlap).toHaveAttribute("aria-valuemin", "0");
    expect(overlap).toHaveAttribute("aria-valuemax", "100");
    expect(overlap).toHaveAttribute("aria-valuenow", "13");
    expect(overlap).toHaveAttribute("aria-valuetext", "12.5% of runtime overlapped");
    const adaBar = screen.getByRole("progressbar", { name: "Ada speaking share" });
    expect(adaBar).toHaveAttribute("aria-valuenow", "60");
    expect(adaBar).toHaveAttribute("aria-valuetext", "60.0% of attributed speaking");
  });

  it("steps with Next, progress segments and arrow keys", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    const controls = screen.getByRole("navigation", { name: "Wrapped sections" });
    expect(screen.getByText("Section 1 of 5: The headline")).toBeTruthy();
    const back = screen.getByRole("button", { name: "Back" });
    expect((back as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText("Section 2 of 5: The cast")).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Go to The cast" }).getAttribute("aria-current"),
    ).toBe("step");

    fireEvent.keyDown(controls, { key: "ArrowRight" });
    expect(screen.getByText("Section 3 of 5: Superlatives")).toBeTruthy();
    fireEvent.keyDown(controls, { key: "ArrowLeft" });
    expect(screen.getByText("Section 2 of 5: The cast")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Go to Coverage & TL;DR" }));
    expect(screen.getByText("Section 5 of 5: Coverage & TL;DR")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("gives segment buttons the shared focus ring and 44px touch targets, and Back/Next touch targets", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    // jsdom cannot measure layout, so assert the class-level treatments:
    // focus-ring is the shared treatment; min-h-11 gives the segment buttons
    // a 44px hit area (visual bar unchanged) and Back/Next use the shared
    // touch-target utility (also 44px). No segment button may remove the outline.
    const segments = screen.getAllByRole("button", { name: /^Go to / });
    expect(segments).toHaveLength(5);
    for (const segment of segments) {
      expect(segment).toHaveClass("min-h-11");
      expect(segment).toHaveClass("items-center");
      expect(segment).toHaveClass("focus-ring");
      // ui-token-allow: outline-none
      expect(segment.className).not.toContain("outline-none");
      // Inner bar track: the visible segment bar inside the 44px button is
      // full-width (w-full) at h-1.5 — pinning it keeps the visual bar from
      // quietly growing/shrinking independent of the touch target.
      const bar = segment.querySelector("span");
      expect(bar).not.toBeNull();
      expect(bar).toHaveClass("w-full");
      expect(bar).toHaveClass("h-1.5");
    }
    expect(screen.getByRole("button", { name: "Back" })).toHaveClass("touch-target");
    expect(screen.getByRole("button", { name: "Next" })).toHaveClass("touch-target");
  });

  it("copies the TL;DR summary through the clipboard API", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    fireEvent.click(screen.getByRole("button", { name: /Copy summary/ }));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    const copied = writeText.mock.calls[0]?.[0] as string;
    expect(copied).toContain("Most talkative: Ada");
  });

  it("uses instant scrolling instead of smooth under prefers-reduced-motion", () => {
    const original = window.matchMedia;
    window.matchMedia = vi.fn().mockReturnValue({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }) as typeof window.matchMedia;
    try {
      render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
      fireEvent.click(screen.getByRole("button", { name: "Next" }));
      expect(HTMLElement.prototype.scrollIntoView).toHaveBeenCalledWith({
        behavior: "auto",
        block: "start",
      });
    } finally {
      window.matchMedia = original;
    }
  });

  it("does not fetch episode face-off data at episode scope", () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    expect(listEpisodes).not.toHaveBeenCalled();
    expect(getEpisodeStats).not.toHaveBeenCalled();
  });

  it("finds no serious or critical axe violations", async () => {
    render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
    await expectNoSeriousAxeViolations(document.body);
  });

  it("shows final numerals immediately under prefers-reduced-motion", () => {
    const original = window.matchMedia;
    window.matchMedia = vi.fn().mockReturnValue({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }) as typeof window.matchMedia;
    try {
      render(<WrappedStats stats={twoPersonEpisode()} scopeLabel="This episode" />);
      // Animated copy is aria-hidden; with reduced motion it already shows
      // the settled value instead of counting up from zero.
      const animated = document.querySelector('.wrapped-hero-num > span[aria-hidden="true"]');
      expect(animated?.textContent).toBe("3h 11m");
    } finally {
      window.matchMedia = original;
    }
  });
});

describe("WrappedStats (show scope)", () => {
  it("adds the episode face-off from per-episode stats", async () => {
    listEpisodes.mockResolvedValue({
      items: [makeEpisode({ id: "ep-1", title: "Pilot" })] as Episode[],
      total: 1,
      limit: 100,
      offset: 0,
    });
    getEpisodeStats.mockResolvedValue(
      makeEpisodeStats({ runtime_s: 3600, speech_s: 2400, silence_s: 600 }),
    );
    render(<WrappedStats stats={makeRollupStats()} scopeLabel="The whole show" showId="show-1" />);
    expect(screen.getByText("Section 1 of 6: The headline")).toBeTruthy();
    await waitFor(() => expect(screen.getByText("Pilot")).toBeTruthy());
    expect(screen.getByText(/speaking 40m 0s/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Go to Episode face-off" })).toBeTruthy();
  });

  it("reports failure instead of 'no stats yet' when every episode-stats fetch fails", async () => {
    listEpisodes.mockResolvedValue({
      items: [makeEpisode({ id: "ep-1", title: "Pilot" })] as Episode[],
      total: 1,
      limit: 100,
      offset: 0,
    });
    getEpisodeStats.mockRejectedValue(new Error("boom"));
    render(<WrappedStats stats={makeRollupStats()} scopeLabel="The whole show" showId="show-1" />);
    expect(await screen.findByText(/Episode stats could not be loaded for 1 episode/)).toBeTruthy();
    expect(screen.queryByText(/No episode-level stats yet/)).toBeNull();
    // The face-off failure stays inside its own section; the rest still renders.
    expect(screen.getAllByText("The headline").length).toBeGreaterThan(0);
    expect(screen.getByRole("progressbar", { name: "Overlapped share of runtime" })).toBeTruthy();
  });

  it("reports failure instead of 'no stats yet' when the episode list itself fails", async () => {
    listEpisodes.mockRejectedValue(new Error("boom"));
    render(<WrappedStats stats={makeRollupStats()} scopeLabel="The whole show" showId="show-1" />);
    expect(await screen.findByText(/Episode list unavailable/)).toBeTruthy();
    expect(screen.queryByText(/No episode-level stats yet/)).toBeNull();
  });

  it("discloses truncation when the show has more episodes than were loaded", async () => {
    listEpisodes.mockResolvedValue({
      items: [makeEpisode({ id: "ep-1", title: "Pilot" })] as Episode[],
      total: 140,
      limit: 100,
      offset: 0,
    });
    getEpisodeStats.mockResolvedValue(makeEpisodeStats({ runtime_s: 3600 }));
    render(<WrappedStats stats={makeRollupStats()} scopeLabel="The whole show" showId="show-1" />);
    expect(await screen.findByText(/Showing the first 1 of 140 episodes/)).toBeTruthy();
  });

  it("keeps the rest of Wrapped rendered while the face-off query is pending", () => {
    listEpisodes.mockReturnValue(new Promise<never>(() => {}));
    render(<WrappedStats stats={makeRollupStats()} scopeLabel="The whole show" showId="show-1" />);
    expect(screen.getByText("Section 1 of 6: The headline")).toBeTruthy();
    expect(screen.getAllByText("Overlap meter").length).toBeGreaterThan(0);
    expect(screen.getByText("Loading episode stats…")).toBeTruthy();
  });
});
