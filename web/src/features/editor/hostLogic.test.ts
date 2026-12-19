import { describe, expect, it } from "vitest";
import type { EditSession } from "../../api/types";
import {
  collectImports,
  friendlyEditorFileName,
  isProjectSave,
  mastersNotice,
  missingMediaCount,
  scrubToken,
  withToken,
} from "./hostLogic";

const PROJECT_JSON = '{"format":"filmcraft.project","schema_version":19,"project":{}}';
// Copy into a fresh Uint8Array so the buffer belongs to the jsdom realm:
// Node's TextEncoder returns a cross-realm ArrayBuffer that `instanceof`
// would reject, unlike the same-realm buffers a browser editor posts.
const bytesOf = (text: string): ArrayBuffer =>
  new Uint8Array(new TextEncoder().encode(text)).buffer as ArrayBuffer;

/** Deliberately malformed fixtures: the parser tolerates them at runtime. */
type SessionFiles = Partial<Pick<EditSession, "media" | "resources">>;
const filesOf = (value: unknown): SessionFiles => value as SessionFiles;
const mediaOf = (value: unknown): EditSession["media"] => value as EditSession["media"];

describe("withToken", () => {
  it("keeps the path and existing query, drops the origin", () => {
    expect(withToken("/api/episodes/e/edit/project?browser=1", "tok")).toBe(
      "/api/episodes/e/edit/project?browser=1&token=tok",
    );
    expect(withToken("/api/episodes/e/edit/media/a%20b.mp4", "tok")).toBe(
      "/api/episodes/e/edit/media/a%20b.mp4?token=tok",
    );
    expect(withToken("https://elsewhere.invalid/api/x", "tok")).toBe("/api/x?token=tok");
  });
});

describe("collectImports", () => {
  it("merges media and resources into one namespace", () => {
    const { imports, conflicts, invalid } = collectImports({
      media: [
        { name: "a.mp4", url: "/media/a.mp4", kind: "video" },
        { name: "b.wav", url: "/media/b.wav", kind: "audio" },
      ],
      resources: [
        {
          name: "logo.png",
          url: "/resources/logo.png",
          kind: "image",
          id: "0b9d6a2e-0000-4000-8000-000000000000",
        },
      ],
    });
    expect(conflicts).toEqual([]);
    expect(invalid).toBe(0);
    expect(imports.map((item) => [item.name, item.source])).toEqual([
      ["a.mp4", "media"],
      ["b.wav", "media"],
      ["logo.png", "resource"],
    ]);
  });

  it("keeps the first entry and reports a duplicate name", () => {
    const { imports, conflicts } = collectImports({
      media: [{ name: "shared", url: "/media/shared", kind: "video" }],
      resources: [
        {
          name: "shared",
          url: "/resources/shared",
          kind: "image",
          id: "0b9d6a2e-0000-4000-8000-000000000001",
        },
      ],
    });
    expect(conflicts).toEqual(["shared"]);
    expect(imports).toHaveLength(1);
    expect(imports[0].url).toBe("/media/shared");
  });

  it("counts malformed entries instead of dropping them silently", () => {
    const { imports, invalid } = collectImports(
      filesOf({
        media: [{}, null, { name: "ok.wav", url: "/media/ok.wav" }, { name: 42, url: "/x" }],
        resources: [{ name: "no-url" }],
      }),
    );
    expect(invalid).toBe(4);
    expect(imports.map((item) => item.name)).toEqual(["ok.wav"]);
  });

  it("tolerates an empty or malformed session", () => {
    expect(collectImports(null)).toEqual({ imports: [], conflicts: [], invalid: 0 });
    expect(collectImports(filesOf({ media: [{}, null] }))).toEqual({
      imports: [],
      conflicts: [],
      invalid: 2,
    });
  });

  it("carries a stated master size and null otherwise", () => {
    const { imports } = collectImports({
      media: [
        { name: "a.mov", url: "/media/a.mov", kind: "angle", size_bytes: 11_029_612_157 },
        { name: "b.wav", url: "/media/b.wav", kind: "mic" },
      ],
    });
    expect(imports.map((item) => item.sizeBytes)).toEqual([11_029_612_157, null]);
  });
});

describe("mastersNotice", () => {
  it("names the count, the total size and where the files live", () => {
    const notice = mastersNotice({
      media: mediaOf([
        { name: "a.mov", size_bytes: 20_000_000_000 },
        { name: "b.wav", size_bytes: 1_500_000_000 },
      ]),
    });
    expect(notice).toContain("Full-resolution masters");
    expect(notice).toContain("all 2 files");
    expect(notice).toContain("(about 20 GB)");
    expect(notice).toContain("releases them when the tab closes");
    expect(notice).toContain("free disk in the browser profile");
  });

  it("omits the size when an item does not state one, and stays silent without media", () => {
    const partial = mastersNotice({ media: mediaOf([{ name: "a.mov" }, { name: "b.mov" }]) });
    expect(partial).toContain("all 2 files download");
    expect(partial).not.toContain("about");
    expect(mastersNotice({ media: [] })).toBeNull();
    expect(mastersNotice(null)).toBeNull();
  });
});

describe("isProjectSave", () => {
  it("accepts .fcproj names and the extensionless project document", () => {
    // The document opened from /edit/project?browser=1 saves as `project`.
    expect(isProjectSave("project", bytesOf(PROJECT_JSON))).toBe(true);
    expect(isProjectSave("My Cut.fcproj", bytesOf("anything"))).toBe(true);
    // Exports are downloads, never revisions.
    expect(isProjectSave("episode.mp4", bytesOf("\u0000\u0000\u0000\u0018ftyp"))).toBe(false);
    expect(isProjectSave("captions.srt", bytesOf("1\n00:00:00,000 --> 00:00:01,000\nhi\n"))).toBe(
      false,
    );
    expect(isProjectSave("project", bytesOf('{"format":"something.else"}'))).toBe(false);
    expect(isProjectSave("project", null)).toBe(false);
  });

  it("parses JSON when whitespace or key order moves the prefix", () => {
    expect(
      isProjectSave("project", bytesOf('\n  {"format":"filmcraft.project","schema_version":19}')),
    ).toBe(true);
    expect(
      isProjectSave("project", bytesOf('{"schema_version":19,"format":"filmcraft.project"}')),
    ).toBe(true);
    expect(
      isProjectSave("project", bytesOf('{"schema_version":19,"format":"something.else"}')),
    ).toBe(false);
    // Truncated or non-JSON bodies stay downloads.
    expect(isProjectSave("project", bytesOf('{"format":'))).toBe(false);
  });

  it("accepts a Uint8Array as well as an ArrayBuffer", () => {
    expect(isProjectSave("project", new TextEncoder().encode(PROJECT_JSON))).toBe(true);
  });
});

describe("missingMediaCount", () => {
  it("handles every shape openProject may report", () => {
    expect(missingMediaCount(null)).toBe(0);
    expect(missingMediaCount({ missingMedia: 0 })).toBe(0);
    expect(missingMediaCount({ missingMedia: 3 })).toBe(3);
    expect(missingMediaCount({ missingMedia: ["a", "b"] })).toBe(2);
    expect(missingMediaCount({ missingMedia: { a: 1, b: 2 } })).toBe(2);
    expect(missingMediaCount({ missingMedia: true })).toBe(1);
    expect(missingMediaCount({ missingMedia: "2 files" })).toBe(1);
  });
});

describe("friendlyEditorFileName", () => {
  it("strips the minted ds-{session}-{n}- prefix", () => {
    expect(friendlyEditorFileName("ds-0123abcd4567ef89-1-my-clip.mp4")).toBe("my-clip.mp4");
    expect(friendlyEditorFileName("ds-0123abcd4567ef89-12-logo.png")).toBe("logo.png");
    expect(friendlyEditorFileName("ds-0123abcd4567ef89-3-brand-serif")).toBe("brand-serif");
  });

  it("leaves plain names unchanged", () => {
    expect(friendlyEditorFileName("a.mp4")).toBe("a.mp4");
    expect(friendlyEditorFileName("ds-not-a-virtual-name.mp4")).toBe("ds-not-a-virtual-name.mp4");
  });
});

describe("scrubToken", () => {
  it("removes capability tokens from displayed text", () => {
    expect(scrubToken("/api/episodes/e/edit/media/x.mp4?token=abc123: HTTP 401")).toBe(
      "/api/episodes/e/edit/media/x.mp4?token=…: HTTP 401",
    );
    expect(scrubToken("no token here")).toBe("no token here");
  });
});
