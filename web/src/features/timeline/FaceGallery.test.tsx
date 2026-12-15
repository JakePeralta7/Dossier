import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeSource, makeTrack } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { FaceGallery } from "./FaceGallery";

describe("FaceGallery", () => {
  it("labels each tile with the friendly face label, never the raw cluster", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    const source = makeSource({ id: "source-cam", key: "cam1" });
    const track = makeTrack({
      id: "track-1",
      source_id: source.id,
      cluster: "cam1:c1",
      start_s: 30,
      end_s: 40,
    });
    render(<FaceGallery tracks={[track]} selectedSourceId={source.id} onSelect={onSelect} />);

    expect(screen.getByText("Face 1")).toBeInTheDocument();
    expect(screen.getByText("0:30–0:40")).toBeInTheDocument();
    expect(screen.queryByText("cam1:c1")).not.toBeInTheDocument();
    expect(screen.queryByText("Unknown speaker")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Face 1/ }));
    expect(onSelect).toHaveBeenCalledWith(track);
  });

  it("shows the delayed loading state instead of the empty state while fetching", () => {
    vi.useFakeTimers();
    try {
      render(<FaceGallery tracks={[]} selectedSourceId="source-cam" onSelect={() => {}} loading />);
      expect(screen.queryByText("No face tracks")).not.toBeInTheDocument();
      expect(screen.queryByText("Loading face gallery…")).not.toBeInTheDocument();
      act(() => vi.advanceTimersByTime(250));
      expect(screen.getByText("Loading face gallery…")).toBeInTheDocument();
      expect(screen.queryByText("No face tracks")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
