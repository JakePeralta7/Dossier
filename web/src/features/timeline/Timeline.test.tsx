import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeSource, makeTrack, makeTurn } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { Timeline } from "./Timeline";

const source = makeSource({ id: "source-mic", key: "host" });

function renderTimeline(onSeek = vi.fn()) {
  render(
    <Timeline
      duration={100}
      currentTime={25}
      tracks={[makeTrack({ id: "track-1", cluster: "cam1:c1", start_s: 30, end_s: 40 })]}
      turns={[makeTurn({ id: "turn-1", cluster: "SPEAKER_00", start_s: 10, end_s: 20 })]}
      sources={[source]}
      selectedSourceId={source.id}
      onSeek={onSeek}
    />,
  );
  return onSeek;
}

describe("Timeline accessibility", () => {
  it("exposes the playback position as a labelled progressbar", () => {
    renderTimeline();
    const progress = screen.getByRole("progressbar", { name: "Playback position" });
    expect(progress).toHaveAttribute("aria-valuemin", "0");
    expect(progress).toHaveAttribute("aria-valuemax", "100");
    expect(progress).toHaveAttribute("aria-valuenow", "25");
    expect(progress).toHaveAttribute("aria-valuetext", "0:25 of 1:40");
  });

  it("clamps the announced position when currentTime runs past the duration", () => {
    render(
      <Timeline
        duration={100}
        currentTime={125}
        tracks={[]}
        turns={[]}
        sources={[source]}
        selectedSourceId={source.id}
        onSeek={() => {}}
      />,
    );
    const progress = screen.getByRole("progressbar", { name: "Playback position" });
    expect(progress).toHaveAttribute("aria-valuemax", "100");
    expect(progress).toHaveAttribute("aria-valuenow", "100");
    expect(progress).toHaveAttribute("aria-valuetext", "1:40 of 1:40");
  });

  it("gives each block an accessible name", () => {
    renderTimeline();
    expect(
      screen.getByRole("button", { name: "Speaker turn (Unknown speaker) from 0:10 to 0:20" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Face 1 track from 0:30 to 0:40" }),
    ).toBeInTheDocument();
  });

  it("seeks to the middle of a clicked block", async () => {
    const user = userEvent.setup();
    const onSeek = renderTimeline();
    await user.click(
      screen.getByRole("button", { name: "Speaker turn (Unknown speaker) from 0:10 to 0:20" }),
    );
    expect(onSeek).toHaveBeenCalledWith(15);
  });

  it("shows the empty state when the duration is unknown", () => {
    render(
      <Timeline
        duration={0}
        currentTime={0}
        tracks={[]}
        turns={[]}
        sources={[]}
        selectedSourceId=""
        onSeek={() => {}}
      />,
    );
    expect(screen.getByText("No duration yet")).toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("shows the delayed loading state instead of the empty state while fetching", () => {
    vi.useFakeTimers();
    try {
      render(
        <Timeline
          duration={0}
          currentTime={0}
          tracks={[]}
          turns={[]}
          sources={[]}
          selectedSourceId=""
          onSeek={() => {}}
          loading
        />,
      );
      // Before the delay elapses: no spinner flash, and crucially no
      // misleading empty state while the data is still in flight.
      expect(screen.queryByText("No duration yet")).not.toBeInTheDocument();
      expect(screen.queryByText("Loading timeline…")).not.toBeInTheDocument();
      act(() => vi.advanceTimersByTime(250));
      expect(screen.getByText("Loading timeline…")).toBeInTheDocument();
      expect(screen.queryByText("No duration yet")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
