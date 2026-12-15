import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeFaceCluster } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { FaceClusterQueue } from "./FaceClusterQueue";

describe("FaceClusterQueue", () => {
  it("shows the empty line only once loaded with no clusters", () => {
    render(<FaceClusterQueue clusters={[]} selectedKey={null} onSelect={() => {}} />);
    expect(screen.getByText("No face clusters yet.")).toBeInTheDocument();
  });

  it("shows the delayed loading state instead of the empty line while fetching", () => {
    vi.useFakeTimers();
    try {
      render(<FaceClusterQueue clusters={[]} selectedKey={null} onSelect={() => {}} loading />);
      expect(screen.queryByText("No face clusters yet.")).not.toBeInTheDocument();
      expect(screen.queryByText("Loading face clusters…")).not.toBeInTheDocument();
      act(() => vi.advanceTimersByTime(250));
      expect(screen.getByText("Loading face clusters…")).toBeInTheDocument();
      expect(screen.queryByText("No face clusters yet.")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("selects a cluster when its row is clicked", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(
      <FaceClusterQueue
        clusters={[makeFaceCluster({ key: "cam1:c1", person_name: null })]}
        selectedKey={null}
        onSelect={onSelect}
      />,
    );

    await user.click(screen.getByRole("option", { name: /Unidentified/ }));
    expect(onSelect).toHaveBeenCalledWith("cam1:c1");
  });
});
