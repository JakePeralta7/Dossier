import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { renderWithQuery as render } from "../../test/query";
import { UnattributedTurnsSection } from "./UnattributedTurns";

vi.mock("../../api/client", () => ({
  api: {
    listUnattributedTurns: vi.fn(),
    assignTurnSpeaker: vi.fn(),
    runSpeakerResolution: vi.fn(),
  },
}));

const listUnattributedTurns = vi.mocked(api.listUnattributedTurns);
const assignTurnSpeaker = vi.mocked(api.assignTurnSpeaker);

const PAGE = {
  items: [
    {
      turn_id: "turn-1",
      cluster: "S1",
      start_s: 65,
      end_s: 72,
      snippet: "an unclear remark",
      candidates: [
        { person_id: "p-ada", person_name: "Ada", kind: "voiceprint", score: 0.71 },
        { person_id: "p-ben", person_name: "Ben", kind: "asd", score: 0.4 },
      ],
    },
  ],
  total: 1,
  limit: 500,
  offset: 0,
};

describe("UnattributedTurnsSection", () => {
  beforeEach(() => {
    listUnattributedTurns.mockReset();
    assignTurnSpeaker.mockReset();
    vi.mocked(api.runSpeakerResolution).mockReset();
  });

  it("renders snippet and scored candidates and assigns on click", async () => {
    listUnattributedTurns
      .mockResolvedValueOnce(PAGE)
      .mockResolvedValue({ items: [], total: 0, limit: 500, offset: 0 });
    assignTurnSpeaker.mockResolvedValue({
      turn_id: "turn-1",
      person_id: "p-ada",
      person_name: "Ada",
      kind: "manual",
      score: 1,
      confidence: 1,
      resolved_at: "2026-12-13T00:00:00Z",
    });

    render(<UnattributedTurnsSection episodeId="ep-1" />);

    expect(await screen.findByText("an unclear remark")).toBeInTheDocument();
    expect(screen.getByText(/1:05/)).toBeInTheDocument();
    fireEvent.click(screen.getByText(/Assign to Ada \(0\.71 voiceprint\)/));
    await waitFor(() => expect(assignTurnSpeaker).toHaveBeenCalledWith("ep-1", "turn-1", "p-ada"));
    expect(await screen.findByText("No unattributed turns")).toBeInTheDocument();
  });

  it("shows an unavailable note when the read fails", async () => {
    listUnattributedTurns.mockRejectedValue(new Error("boom"));
    render(<UnattributedTurnsSection episodeId="ep-1" />);
    await waitFor(() =>
      expect(screen.getByText("Unattributed turns unavailable")).toBeInTheDocument(),
    );
  });
});
