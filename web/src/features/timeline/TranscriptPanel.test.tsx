import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { describe, expect, it, vi } from "vitest";
import type { Transcript } from "../../api/types";
import { EPISODE_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { server } from "../../test/server";
import { TranscriptPanel } from "./TranscriptPanel";

function makeTranscript(segmentCount: number): Transcript {
  return {
    version: 1,
    backend: "faster-whisper",
    model: "test-model",
    language: "he",
    duration_s: segmentCount * 2,
    segments: Array.from({ length: segmentCount }, (_, index) => ({
      start_s: index * 2,
      end_s: index * 2 + 1,
      text: `Segment ${index}`,
      ...(index % 2 === 0 ? { speaker: "mic:host" } : {}),
    })),
  };
}

function serveTranscript(payload: Transcript | null, counter?: { fetches: number }) {
  server.use(
    http.get("/api/episodes/:id/transcript", () => {
      if (counter) counter.fetches += 1;
      if (payload === null) {
        return HttpResponse.json(
          { code: "NotFoundError", detail: "transcript 'x' was not found" },
          { status: 404 },
        );
      }
      return HttpResponse.json(payload);
    }),
  );
}

function renderPanel(onSeek: (seconds: number) => void = vi.fn(), onRunTranscription?: () => void) {
  return render(
    <TranscriptPanel
      episodeId={EPISODE_ID}
      onSeek={onSeek}
      onRunTranscription={onRunTranscription}
    />,
  );
}

describe("TranscriptPanel", () => {
  it("loads lazily on expand, seeks on row click, and links the SRT download", async () => {
    const user = userEvent.setup();
    const onSeek = vi.fn();
    const counter = { fetches: 0 };
    serveTranscript(makeTranscript(2), counter);
    renderPanel(onSeek);

    const toggle = screen.getByRole("button", { name: /show transcript/i });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    // Collapsed: the body node is absent, so aria-controls must be omitted.
    expect(toggle).not.toHaveAttribute("aria-controls");
    expect(counter.fetches).toBe(0);
    expect(screen.queryByText("Segment 0")).not.toBeInTheDocument();

    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-controls", "episode-transcript-body");

    expect(await screen.findByText("Segment 0")).toBeInTheDocument();
    expect(screen.getByText("Segment 1")).toBeInTheDocument();
    // The diarization cluster is shown through the shared speaker label.
    expect(screen.getByText("Host")).toBeInTheDocument();
    expect(counter.fetches).toBe(1);

    const download = screen.getByRole("link", { name: /download srt/i });
    expect(download).toHaveAttribute("href", `/api/episodes/${EPISODE_ID}/captions.srt`);

    expect(
      screen.getByRole("button", { name: /seek to 0:00 to 0:01, Host: Segment 0/i }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /seek to 0:02 to 0:03: segment 1/i }));
    expect(onSeek).toHaveBeenCalledWith(2);
  });

  it("caps rendered rows at 200 with a count note", async () => {
    const user = userEvent.setup();
    serveTranscript(makeTranscript(205));
    renderPanel();

    await user.click(screen.getByRole("button", { name: /show transcript/i }));
    expect(await screen.findByText("Segment 199")).toBeInTheDocument();

    expect(screen.getByText(/Showing 200 of 205 segments\./)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /^Seek to / })).toHaveLength(200);
    expect(screen.queryByText("Segment 204")).not.toBeInTheDocument();
  });

  it("shows an empty state (not an error) when no transcript exists yet", async () => {
    const user = userEvent.setup();
    serveTranscript(null);
    renderPanel();

    await user.click(screen.getByRole("button", { name: /show transcript/i }));

    expect(await screen.findByText("No transcript yet")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /retry/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /download srt/i })).not.toBeInTheDocument();
  });

  it("offers Run transcription in the missing state when a runner is provided", async () => {
    const user = userEvent.setup();
    const onRunTranscription = vi.fn();
    serveTranscript(null);
    renderPanel(vi.fn(), onRunTranscription);

    await user.click(screen.getByRole("button", { name: /show transcript/i }));

    const run = await screen.findByRole("button", { name: /run transcription/i });
    await user.click(run);
    expect(onRunTranscription).toHaveBeenCalledTimes(1);
  });
});
