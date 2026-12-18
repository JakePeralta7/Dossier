import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import faceClusterQueueSource from "./FaceClusterQueue.tsx?raw";
import faceClusterSheetSource from "./FaceClusterSheet.tsx?raw";
import faceEvidenceSource from "./FaceEvidence.tsx?raw";
import { FaceThumb } from "./FaceThumb";
import mergeDialogSource from "./MergeDialog.tsx?raw";
import subjectQueueSource from "./SubjectQueue.tsx?raw";

const FALLBACK = <span data-testid="fallback-icon">icon</span>;

function fallbackWrapper(): HTMLElement {
  const wrapper = screen.getByTestId("fallback-icon").parentElement;
  if (!wrapper) throw new Error("fallback icon has no wrapper");
  return wrapper;
}

describe("FaceThumb", () => {
  it("renders an image with the source, alt text and default classes", () => {
    render(<FaceThumb src="/face/track-1" alt="Face exhibit" fallback={FALLBACK} />);
    const img = screen.getByRole("img", { name: "Face exhibit" });
    expect(img).toHaveAttribute("src", "/face/track-1");
    expect(img).toHaveClass("h-full", "w-full", "object-cover");
    expect(img).not.toHaveAttribute("loading");
  });

  it("forwards the loading hint", () => {
    render(<FaceThumb src="/face/track-1" alt="Face exhibit" fallback={FALLBACK} loading="lazy" />);
    expect(screen.getByRole("img", { name: "Face exhibit" })).toHaveAttribute("loading", "lazy");
  });

  it("swaps the image for the fallback when it fails to load", () => {
    render(<FaceThumb src="/face/track-1" alt="Face exhibit" fallback={FALLBACK} />);
    fireEvent.error(screen.getByRole("img", { name: "Face exhibit" }));
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(screen.getByTestId("fallback-icon")).toBeInTheDocument();
    expect(fallbackWrapper()).toHaveClass(
      "flex",
      "h-full",
      "w-full",
      "items-center",
      "justify-center",
      "bg-bg-muted",
      "text-fg-subtle",
    );
  });

  it("renders the fallback without a request when src is missing", () => {
    const { container } = render(<FaceThumb src={null} alt="Face exhibit" fallback={FALLBACK} />);
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByTestId("fallback-icon")).toBeInTheDocument();
  });

  it("treats undefined src like null", () => {
    const { container } = render(
      <FaceThumb src={undefined} alt="Face exhibit" fallback={FALLBACK} />,
    );
    expect(container.querySelector("img")).toBeNull();
  });

  it("applies custom image and fallback classes", () => {
    render(
      <FaceThumb
        src="/face/track-1"
        alt="Face exhibit"
        fallback={FALLBACK}
        className="h-12 w-12 shrink-0 rounded-sm object-cover"
        fallbackClassName="case-silhouette flex h-full w-full items-center justify-center"
      />,
    );
    expect(screen.getByRole("img", { name: "Face exhibit" })).toHaveClass(
      "h-12",
      "w-12",
      "shrink-0",
      "rounded-sm",
      "object-cover",
    );
    fireEvent.error(screen.getByRole("img", { name: "Face exhibit" }));
    expect(fallbackWrapper()).toHaveClass("case-silhouette");
  });

  it("allows empty alt text for decorative thumbnails", () => {
    const { container } = render(<FaceThumb src="/face/track-1" alt="" fallback={FALLBACK} />);
    expect(container.querySelector("img")).toHaveAttribute("alt", "");
  });
});

describe("review thumbnail call sites", () => {
  const CALL_SITES: Array<[file: string, source: string]> = [
    ["FaceEvidence.tsx", faceEvidenceSource],
    ["SubjectQueue.tsx", subjectQueueSource],
    ["FaceClusterSheet.tsx", faceClusterSheetSource],
    ["MergeDialog.tsx", mergeDialogSource],
    ["FaceClusterQueue.tsx", faceClusterQueueSource],
  ];

  it("all render through FaceThumb and none keep a local failed-state copy", () => {
    for (const [file, source] of CALL_SITES) {
      expect(source, file).toContain('from "./FaceThumb"');
      expect(source, file).not.toContain("onError={() => setFailed(true)}");
    }
  });
});
