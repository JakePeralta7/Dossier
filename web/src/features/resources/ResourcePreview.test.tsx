import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { makeResource, RESOURCE_ID, SHOW_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { ResourceCard } from "./ResourceCard";
import { ResourcePreview } from "./ResourcePreview";

class FakeFontFace {
  static instances: FakeFontFace[] = [];
  family: string;
  source: string;

  constructor(family: string, source: string) {
    this.family = family;
    this.source = source;
    FakeFontFace.instances.push(this);
  }

  load(): Promise<FakeFontFace> {
    return Promise.resolve(this);
  }
}

const added: FakeFontFace[] = [];
const removed: FakeFontFace[] = [];

beforeEach(() => {
  FakeFontFace.instances = [];
  added.length = 0;
  removed.length = 0;
  vi.stubGlobal("FontFace", FakeFontFace);
  Object.defineProperty(document, "fonts", {
    configurable: true,
    value: {
      add: (face: FakeFontFace) => added.push(face),
      delete: (face: FakeFontFace) => removed.push(face),
    },
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  Reflect.deleteProperty(document, "fonts");
});

const fileUrl = `/api/shows/${SHOW_ID}/resources/${RESOURCE_ID}/file`;
const thumbUrl = `/api/shows/${SHOW_ID}/resources/${RESOURCE_ID}/thumb`;

describe("ResourcePreview", () => {
  it("loads a font through FontFace from the same-origin file URL and removes it on unmount", async () => {
    const { unmount } = render(<ResourcePreview resource={makeResource()} />);

    await waitFor(() => expect(added).toHaveLength(1));
    const face = FakeFontFace.instances[0];
    expect(face.source).toContain(fileUrl);
    expect(face.source).not.toContain("blob:");
    expect(screen.getByText(/The quick brown fox/)).toHaveStyle({
      fontFamily: `"dossier-resource-${RESOURCE_ID}"`,
    });

    unmount();
    expect(removed).toContain(face);
  });

  it("renders an image from the file endpoint", () => {
    const { container } = render(
      <ResourcePreview resource={makeResource({ mime: "image/png", filename: "logo.png" })} />,
    );

    const image = container.querySelector("img");
    expect(image).not.toBeNull();
    expect(image).toHaveAttribute("alt", "");
    expect(image).toHaveAttribute("src", fileUrl);
  });

  it("renders a native video player with the thumbnail poster", () => {
    const { container } = render(
      <ResourcePreview resource={makeResource({ mime: "video/mp4", filename: "card.mp4" })} />,
    );

    const video = container.querySelector("video");
    expect(video).not.toBeNull();
    expect(video).toHaveAttribute("controls");
    expect(video).toHaveAttribute("src", fileUrl);
    expect(video).toHaveAttribute("poster", thumbUrl);
  });

  it("renders a native audio player for SFX", () => {
    const { container } = render(
      <ResourcePreview
        resource={makeResource({ kind: "sfx", mime: "audio/wav", filename: "boom.wav" })}
      />,
    );

    const audio = container.querySelector("audio");
    expect(audio).not.toBeNull();
    expect(audio).toHaveAttribute("controls");
    expect(audio).toHaveAttribute("src", fileUrl);
  });

  it("keeps the file link on an archived card", () => {
    render(
      <ResourceCard
        resource={makeResource({ archived_at: "2026-02-01T00:00:00Z" })}
        onReplace={vi.fn()}
        onEdit={vi.fn()}
        onArchive={vi.fn()}
        onRestore={vi.fn()}
      />,
    );

    expect(screen.getByText("Archived")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Open file/ })).toHaveAttribute("href", fileUrl);
  });
});
