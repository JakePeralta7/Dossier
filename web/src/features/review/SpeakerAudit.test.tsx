import { screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { renderWithQuery as render } from "../../test/query";
import { SpeakerAuditSection } from "./SpeakerAudit";

vi.mock("../../api/client", () => ({
  api: { listSpeakerAudit: vi.fn() },
}));

const listSpeakerAudit = vi.mocked(api.listSpeakerAudit);

describe("SpeakerAuditSection", () => {
  beforeEach(() => {
    listSpeakerAudit.mockReset();
  });

  it("renders expected vs detected seconds and the lost/low-activity flags", async () => {
    listSpeakerAudit.mockResolvedValue({
      items: [
        {
          person_id: "p-lost",
          person_name: "Lost Person",
          expected_speech_s: 1200,
          detected_speech_s: 0,
          detected: false,
          reason: "lost",
        },
        {
          person_id: "p-quiet",
          person_name: "Quiet Person",
          expected_speech_s: 300,
          detected_speech_s: 4,
          detected: false,
          reason: "low_activity",
        },
        {
          person_id: "p-ok",
          person_name: "Ok Person",
          expected_speech_s: 900,
          detected_speech_s: 870,
          detected: true,
          reason: "ok",
        },
      ],
      total: 3,
      limit: 500,
      offset: 0,
    });

    render(<SpeakerAuditSection episodeId="ep-1" />);

    expect(await screen.findByText("Lost Person")).toBeInTheDocument();
    expect(screen.getByText("Lost")).toBeInTheDocument();
    expect(screen.getByText("Low activity")).toBeInTheDocument();
    expect(screen.getByText(/1,200 s expected/)).toBeInTheDocument();
    expect(screen.getByText("Ok Person")).toBeInTheDocument();
    expect(listSpeakerAudit).toHaveBeenCalledWith("ep-1", 500, 0, expect.any(AbortSignal));
  });

  it("shows an unavailable note when the read fails", async () => {
    listSpeakerAudit.mockRejectedValue(new Error("boom"));

    render(<SpeakerAuditSection episodeId="ep-1" />);

    await waitFor(() => expect(screen.getByText("Speaker audit unavailable")).toBeInTheDocument());
  });

  it("refetches when the refresh key changes (post-confirmation)", async () => {
    listSpeakerAudit.mockResolvedValue({
      items: [],
      total: 0,
      limit: 500,
      offset: 0,
    });
    const { rerender } = render(<SpeakerAuditSection episodeId="ep-1" refreshKey={0} />);
    await waitFor(() => expect(listSpeakerAudit).toHaveBeenCalledTimes(1));
    rerender(<SpeakerAuditSection episodeId="ep-1" refreshKey={1} />);
    await waitFor(() => expect(listSpeakerAudit).toHaveBeenCalledTimes(2));
  });
});
