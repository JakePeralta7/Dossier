import { act, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from "vitest";
import { ApiError, api } from "../../api/client";
import type { EditSession } from "../../api/types";
import { EPISODE_ID, makeEditSession } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import {
  type FilmCraftEditorApi,
  type FilmCraftImportResult,
  type UseEditorSessionResult,
  useEditorSession,
} from "./useEditorSession";

let captured: UseEditorSessionResult | null = null;

function Harness({ episodeId }: { episodeId?: string }) {
  const session = useEditorSession(episodeId);
  captured = session;
  return (
    <div>
      <span data-testid="status">{session.statusText}</span>
      <iframe
        ref={session.iframeRef}
        key={session.iframeKey}
        src={session.iframeSrc}
        title="FilmCraft editor"
        data-testid="editor"
      />
    </div>
  );
}

function latest(): UseEditorSessionResult {
  if (!captured) throw new Error("hook has not rendered yet");
  return captured;
}

/** Point the rendered iframe at a fake FilmCraft window; returns that window. */
function stubIframe(editor: FilmCraftEditorApi): Window {
  const iframe = screen.getByTestId("editor") as HTMLIFrameElement;
  const fakeWindow = { filmcraft: editor };
  Object.defineProperty(iframe, "contentWindow", { configurable: true, value: fakeWindow });
  return fakeWindow as unknown as Window;
}

function makeEditor(overrides: Partial<FilmCraftEditorApi> = {}): {
  importFiles: Mock<(files: File[]) => Promise<FilmCraftImportResult | void>>;
  openProject: Mock<(src: string | File) => Promise<unknown>>;
} {
  const importFiles = vi.fn(async (files: File[]) => ({
    paths: files.map((file) => `/files/${file.name}`),
    errors: [] as string[],
  }));
  const openProject = vi.fn(async (_src: string | File) => ({ missingMedia: 0 }));
  return {
    importFiles: (overrides.importFiles ?? importFiles) as unknown as Mock<
      (files: File[]) => Promise<FilmCraftImportResult | void>
    >,
    openProject: (overrides.openProject ?? openProject) as unknown as Mock<
      (src: string | File) => Promise<unknown>
    >,
  };
}

function dispatchEditorMessage(
  data: unknown,
  source: unknown,
  origin: string = window.location.origin,
): void {
  const event = new Event("message");
  Object.defineProperties(event, {
    data: { value: data },
    origin: { value: origin },
    source: { value: source },
  });
  act(() => {
    window.dispatchEvent(event);
  });
}

async function flushMicrotasks(): Promise<void> {
  await act(async () => {
    for (let i = 0; i < 50; i += 1) await Promise.resolve();
  });
}

function stubFetch(impl: typeof fetch): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(impl);
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const textBytes = (text: string): Uint8Array => Uint8Array.from(text, (char) => char.charCodeAt(0));

/** A streamed 200 response delivering `payload` in two uneven chunks. */
function streamedResponse(payload: string): Response {
  const all = textBytes(payload);
  const chunks = [all.subarray(0, 3), all.subarray(3)];
  let index = 0;
  const reader = {
    read: async () =>
      index < chunks.length
        ? { done: false, value: chunks[index++] }
        : { done: true, value: undefined },
    cancel: async () => {
      index = chunks.length;
    },
    releaseLock: () => {},
  };
  return {
    ok: true,
    status: 200,
    headers: {
      get: (name: string) =>
        name.toLowerCase() === "content-length" ? String(all.byteLength) : null,
    },
    body: { getReader: () => reader },
    json: async () => ({}),
  } as unknown as Response;
}

/**
 * Install the media/project fetch the streamed import drives. Every GET
 * resolves with streamed bytes for its URL; `handler` may override
 * individual URLs (failures, gated readers).
 */
function stubMediaFetch(handler?: (url: string) => Promise<Response>): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: unknown, _init?: RequestInit) => {
    const url = String(input);
    return handler ? handler(url) : streamedResponse(`bytes:${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function fetchedUrls(fetchMock: ReturnType<typeof vi.fn>): string[] {
  return fetchMock.mock.calls.map(([url]) => String(url));
}

function saveResponse(status: number, body: unknown = {}): Response {
  const statusTexts: Record<number, string> = {
    200: "OK",
    401: "Unauthorized",
    409: "Conflict",
    422: "Unprocessable Entity",
  };
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: statusTexts[status] ?? "",
    json: async () => body,
  } as Response;
}

const PROJECT_BYTES = () =>
  new TextEncoder().encode('{"format":"filmcraft.project","schema_version":19,"project":{}}');

async function renderToEditing(
  session: EditSession,
  editor: FilmCraftEditorApi,
): Promise<{ fakeWindow: Window }> {
  vi.spyOn(api, "createEditSession").mockResolvedValue(session);
  render(<Harness episodeId={EPISODE_ID} />);
  const fakeWindow = stubIframe(editor);
  await waitFor(() => expect(latest().state).toBe("waiting"));
  dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);
  await waitFor(() => expect(latest().state).toBe("editing"));
  return { fakeWindow };
}

beforeEach(() => {
  captured = null;
  // The streamed import drives fetch for every media/resource/project
  // file; save tests replace this with their own PUT stub after editing.
  stubMediaFetch();
  // The session also asks for the desktop bundle's size; tests that care
  // override this, the rest just see the stated size.
  vi.spyOn(api, "getEditBundle").mockResolvedValue({
    url: `/api/episodes/${EPISODE_ID}/edit/bundle/download`,
    archive_name: "pilot-r3-desktop.zip",
    size_bytes: 30_000_000_000,
    files: 3,
  });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(URL, "createObjectURL");
  Reflect.deleteProperty(URL, "revokeObjectURL");
});

describe("useEditorSession", () => {
  it("names the masters cost and the file size before downloading", async () => {
    const editor = makeEditor();
    const session = makeEditSession({
      media: [
        {
          name: "a.mp4",
          url: `/api/episodes/${EPISODE_ID}/edit/media/a.mp4`,
          kind: "video",
          size_bytes: 11_029_612_157,
        },
        {
          name: "b.wav",
          url: `/api/episodes/${EPISODE_ID}/edit/media/b.wav`,
          kind: "audio",
          size_bytes: 1_200_000_000,
        },
      ],
    });
    await renderToEditing(session, editor);

    const warnings = latest().warnings.join("\n");
    expect(warnings).toContain("Full-resolution masters");
    expect(warnings).toContain("all 2 files");
    expect(warnings).toContain("11 GB");
    expect(warnings).toContain("releases them when the tab closes");
  });

  it("fails immediately on a session error: no encode is ever waited for", async () => {
    vi.spyOn(api, "createEditSession").mockRejectedValue(
      new ApiError({
        status: 404,
        message: "not found",
        body: { code: "NotFoundError", detail: "no project" },
      }),
    );
    render(<Harness episodeId={EPISODE_ID} />);
    stubIframe(makeEditor());

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(latest().statusText).toBe("Could not open the editor.");
    expect(latest().warnings.join("\n")).not.toContain("lower-resolution");
  });

  it("imports media then resources in order and warns on conflicts and invalid entries", async () => {
    const editor = makeEditor();
    const fetchMock = stubMediaFetch();
    const session = makeEditSession({
      resources: [
        { name: "logo.png", url: "/edit/resources/logo.png", kind: "image", id: "rid-1" },
        { name: "a.mp4", url: "/edit/resources/a.mp4", kind: "image", id: "rid-2" },
        { name: "broken" } as EditSession["resources"][number],
      ],
    });
    await renderToEditing(session, editor);

    // One streamed File per kept entry, in media-then-resources order.
    const names = editor.importFiles.mock.calls.flatMap(([files]) =>
      files.map((file) => file.name),
    );
    expect(names).toEqual(["a.mp4", "b.wav", "logo.png"]);
    for (const [files] of editor.importFiles.mock.calls) {
      expect(files).toHaveLength(1);
      expect(files[0]).toBeInstanceOf(File);
    }
    // The token rides the host's streamed fetch URLs, never the editor.
    const mediaUrls = fetchedUrls(fetchMock).filter((url) => !url.includes("/edit/project"));
    expect(mediaUrls).toHaveLength(3);
    for (const url of mediaUrls) {
      expect(url).toContain("token=test-token");
    }
    expect(latest().warnings.join("\n")).toMatch(/Duplicate/);
    expect(latest().warnings.join("\n")).toMatch(/1 file was skipped/);
  });

  it("surfaces a missing-media warning and count after opening the project", async () => {
    const editor = makeEditor({
      openProject: vi.fn(async () => ({ missingMedia: 2 })) as FilmCraftEditorApi["openProject"],
    });
    await renderToEditing(makeEditSession(), editor);

    expect(latest().state).toBe("editing");
    expect(latest().missingMediaCount).toBe(2);
    expect(latest().warnings.join("\n")).toContain("2 missing media files");
    // The project is streamed by the host and handed over as a File
    // named by the last path segment of its session URL.
    expect(editor.openProject).toHaveBeenCalledTimes(1);
    const [projectSrc] = editor.openProject.mock.calls[0] as [string | File];
    expect(projectSrc).toBeInstanceOf(File);
    expect((projectSrc as File).name).toBe("project");
  });

  it("scrubs the capability token out of a flow error shown to the operator", async () => {
    vi.spyOn(api, "createEditSession").mockRejectedValue(
      new Error("GET /api/episodes/e/edit/media/x.mp4?token=super-secret: HTTP 401"),
    );
    render(<Harness episodeId={EPISODE_ID} />);
    stubIframe(makeEditor());

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(latest().error).not.toContain("super-secret");
    expect(latest().error).toContain("token=…");
  });

  it("surfaces the editor's import rejection detail, token-scrubbed", async () => {
    const editor = makeEditor({
      importFiles: vi.fn(async () => {
        throw new Error("engine refused: bad moov token=super-secret");
      }) as unknown as FilmCraftEditorApi["importFiles"],
    });
    vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);

    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(latest().error).toContain("engine refused: bad moov");
    expect(latest().error).not.toContain("super-secret");
  });

  it("states the desktop bundle's size for the live session", async () => {
    const editor = makeEditor();
    await renderToEditing(makeEditSession(), editor);

    await waitFor(() => expect(latest().bundle).toEqual({ sizeBytes: 30_000_000_000, files: 3 }));
    expect(api.getEditBundle).toHaveBeenCalledWith(EPISODE_ID, "test-token");
  });

  it("re-checks the plan and starts the download through a transient link", async () => {
    const editor = makeEditor();
    await renderToEditing(makeEditSession(), editor);
    await waitFor(() => expect(latest().bundle).not.toBeNull());
    const plan = vi.mocked(api.getEditBundle);
    plan.mockClear();

    let clickedHref: string | null = null;
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      clickedHref = this.getAttribute("href");
    });

    await latest().downloadBundle();

    // The plan is fetched again so a moved head or expired session fails
    // before the browser navigates.
    expect(plan).toHaveBeenCalledWith(EPISODE_ID, "test-token");
    expect(clickedHref).toBe(`/api/episodes/${EPISODE_ID}/edit/bundle/download?token=test-token`);
    expect(document.querySelector("a[download]")).toBeNull();
    click.mockRestore();
  });

  it("reports a failed download instead of saving an error envelope", async () => {
    const editor = makeEditor();
    await renderToEditing(makeEditSession(), editor);
    await waitFor(() => expect(latest().bundle).not.toBeNull());
    vi.mocked(api.getEditBundle).mockRejectedValue(
      new ApiError({
        status: 409,
        message: "the edit project moved since this editor session was opened",
        body: {
          code: "ConflictError",
          detail: "the edit project moved since this editor session was opened",
        },
      }),
    );

    let clicked = false;
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {
      clicked = true;
    });

    await latest().downloadBundle();

    await waitFor(() => expect(latest().statusText).toBe("Download failed."));
    expect(clicked).toBe(false);
    expect(latest().error).toContain("moved since this editor session");
    click.mockRestore();
  });

  it("leaves the bundle action off when the size lookup fails", async () => {
    vi.spyOn(api, "getEditBundle").mockRejectedValue(new Error("not now"));
    const editor = makeEditor();
    await renderToEditing(makeEditSession(), editor);

    expect(latest().bundle).toBeNull();
    expect(() => latest().downloadBundle()).not.toThrow();
  });

  it("retries a transient import failure once", async () => {
    const importFiles = vi
      .fn(async (files: File[]) => ({
        paths: files.map((file) => `/files/${file.name}`),
        errors: [] as string[],
      }))
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const editor = makeEditor({
      importFiles: importFiles as unknown as FilmCraftEditorApi["importFiles"],
    });
    await renderToEditing(makeEditSession(), editor);

    expect(latest().state).toBe("editing");
    // First file: one failed attempt + one retry; remaining files once each.
    expect(importFiles).toHaveBeenCalledTimes(4);
  });

  it("retries the whole fetch+import attempt when the streamed fetch fails once", async () => {
    const editor = makeEditor();
    let failed = false;
    const fetchMock = stubMediaFetch(async (url) => {
      if (!failed && url.includes("/edit/media/a.mp4")) {
        failed = true;
        throw new TypeError("Failed to fetch");
      }
      return streamedResponse(`bytes:${url}`);
    });
    await renderToEditing(makeEditSession(), editor);

    expect(latest().state).toBe("editing");
    // The failed fetch rejects before the editor is called, so only the
    // three successful imports reach importFiles; a.mp4 is fetched twice.
    expect(editor.importFiles).toHaveBeenCalledTimes(3);
    const urls = fetchedUrls(fetchMock);
    expect(urls.filter((url) => url.includes("/edit/media/a.mp4"))).toHaveLength(2);
    expect(urls).toHaveLength(5);
  });

  it("names each file's size in the importing status", async () => {
    const editor = makeEditor();
    let releaseSecondChunk: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      releaseSecondChunk = resolve;
    });
    stubMediaFetch(async (url) => {
      if (!url.includes("/edit/media/a.mp4")) return streamedResponse(`bytes:${url}`);
      let step = 0;
      const reader = {
        read: async () => {
          step += 1;
          if (step === 1) return { done: false, value: textBytes("ab") };
          if (step === 2) {
            await gate;
            return { done: false, value: textBytes("cd") };
          }
          return { done: true, value: undefined };
        },
        cancel: async () => {
          releaseSecondChunk();
          step = 99;
        },
        releaseLock: () => {},
      };
      return {
        ok: true,
        status: 200,
        headers: {
          get: (name: string) => (name.toLowerCase() === "content-length" ? "4" : null),
        },
        body: { getReader: () => reader },
        json: async () => ({}),
      } as unknown as Response;
    });
    const session = makeEditSession();
    session.media = [
      { ...session.media[0], size_bytes: 11_029_612_157 },
      ...session.media.slice(1),
    ];
    vi.spyOn(api, "createEditSession").mockResolvedValue(session);
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);

    await waitFor(() => expect(latest().state).toBe("importing"));
    expect(latest().statusText).toContain("Loading file 1 of 3: a.mp4 (10 GB)");

    releaseSecondChunk();
    await waitFor(() => expect(latest().state).toBe("editing"));
  });

  it("shows MB progress in the importing status while a file streams", async () => {
    const editor = makeEditor();
    let releaseSecondChunk: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      releaseSecondChunk = resolve;
    });
    stubMediaFetch(async (url) => {
      if (!url.includes("/edit/media/a.mp4")) return streamedResponse(`bytes:${url}`);
      let step = 0;
      const reader = {
        read: async () => {
          step += 1;
          if (step === 1) return { done: false, value: textBytes("ab") };
          if (step === 2) {
            await gate;
            return { done: false, value: textBytes("cd") };
          }
          return { done: true, value: undefined };
        },
        cancel: async () => {
          releaseSecondChunk();
          step = 99;
        },
        releaseLock: () => {},
      };
      return {
        ok: true,
        status: 200,
        headers: {
          get: (name: string) => (name.toLowerCase() === "content-length" ? "4" : null),
        },
        body: { getReader: () => reader },
        json: async () => ({}),
      } as unknown as Response;
    });
    vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);

    await waitFor(() => expect(latest().statusText).toContain("MB"));
    expect(latest().statusText).toMatch(/Loading file 1 of 3/);

    releaseSecondChunk();
    await waitFor(() => expect(latest().state).toBe("editing"));
  });

  it("aborts an in-flight streamed import when the generation is reopened away", async () => {
    const editor = makeEditor();
    let gateUsed = false;
    let releaseRead: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      releaseRead = resolve;
    });
    const fetchMock = stubMediaFetch(async (url) => {
      if (gateUsed || !url.includes("/edit/media/a.mp4")) {
        return streamedResponse(`bytes:${url}`);
      }
      gateUsed = true;
      let step = 0;
      const reader = {
        read: async () => {
          step += 1;
          if (step === 1) return { done: false, value: textBytes("ab") };
          if (step === 2) {
            await gate;
            return { done: false, value: textBytes("cd") };
          }
          return { done: true, value: undefined };
        },
        cancel: async () => {
          releaseRead();
        },
        releaseLock: () => {},
      };
      return {
        ok: true,
        status: 200,
        headers: {
          get: (name: string) => (name.toLowerCase() === "content-length" ? "4" : null),
        },
        body: { getReader: () => reader },
        json: async () => ({}),
      } as unknown as Response;
    });
    vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const firstWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, firstWindow);
    await waitFor(() => expect(latest().state).toBe("importing"));

    act(() => {
      latest().reopen();
    });

    // Retiring the old generation aborts its streamed fetch signal.
    await waitFor(() => {
      const signals = fetchMock.mock.calls
        .map(([, init]) => (init as RequestInit | undefined)?.signal)
        .filter(Boolean) as AbortSignal[];
      expect(signals.some((signal) => signal.aborted)).toBe(true);
    });

    // The new generation completes cleanly with ungated fetches.
    await waitFor(() => expect(latest().iframeKey).toBe(1));
    const secondWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, secondWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));
    expect(editor.importFiles).toHaveBeenCalledTimes(3);
  });

  it("surfaces the editor's import errors, token-scrubbed", async () => {
    const editor = makeEditor({
      importFiles: vi.fn(async (files: File[]) => ({
        paths: files.map((file) => `/files/${file.name}`),
        errors: ["engine said no: unsupported stream token=super-secret"],
      })) as unknown as FilmCraftEditorApi["importFiles"],
    });
    vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);

    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(latest().error).toContain("engine said no: unsupported stream");
    expect(latest().error).not.toContain("super-secret");
  });

  it("saves a project under If-Match and lands in saved with the revision copy", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    const fetchMock = stubFetch(async () => saveResponse(200, { revision: 7 }));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().state).toBe("saved"));

    expect(latest().statusText).toMatch(/Saved r7/);
    expect(latest().savedRevision).toBe(7);
    expect(latest().canReopen).toBe(true);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/episodes/11111111-1111-4111-8111-111111111111/edit/project?browser=1");
    expect(url).not.toContain("token=");
    expect(init.method).toBe("PUT");
    expect(init.headers).toEqual({
      "Content-Type": "application/octet-stream",
      "If-Match": '"rev-3"',
      "X-Dossier-Edit-Token": "test-token",
    });
  });

  it("refuses a second save after a successful save with can-no-longer-save wording", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    stubFetch(async () => saveResponse(200, { revision: 7 }));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().state).toBe("saved"));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().error).toMatch(/can no longer save/));
    expect(latest().error).toMatch(/Nothing was written/);
    expect(latest().state).toBe("saved");
  });

  it("maps a 409 save to stale with the nothing-written consequence", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    stubFetch(async () => saveResponse(409));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().state).toBe("stale"));

    expect(latest().error).toContain("Nothing was written");
    expect(latest().canReopen).toBe(true);
  });

  it("maps a 401 save to expired with the nothing-written consequence", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    stubFetch(async () => saveResponse(401));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().state).toBe("expired"));

    expect(latest().error).toContain("Nothing was written");
    expect(latest().canReopen).toBe(true);
  });

  it("keeps an expired session expired on a later save instead of relabelling it stale", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    stubFetch(async () => saveResponse(401));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().state).toBe("expired"));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().error).toMatch(/Nothing was written/));
    expect(latest().state).toBe("expired");
    expect(latest().statusText).toMatch(/expired/);
    expect(latest().error).not.toContain("can no longer save");
  });

  it("keeps editing on a 422 save and includes the server detail", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    stubFetch(async () => saveResponse(422, { detail: "Project format unsupported" }));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await waitFor(() => expect(latest().error).toContain("Project format unsupported"));

    expect(latest().state).toBe("editing");
    expect(latest().statusText).toMatch(/Save failed/);
  });

  it("refuses a save whose bytes never arrived and writes nothing", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    const fetchMock = stubFetch(async () => saveResponse(200, { revision: 7 }));

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: "not-bytes" },
      fakeWindow,
    );
    await waitFor(() => expect(latest().error).toContain("empty save"));
    expect(latest().error).toContain("Nothing was written");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("downloads a non-project save and revokes the object URL after 60s", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    const createObjectURL = vi.fn(() => "blob:fake-download");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: createObjectURL,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: revokeObjectURL,
    });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    vi.useFakeTimers();
    dispatchEditorMessage(
      {
        type: "filmcraft:save",
        name: "export.mp4",
        bytes: new TextEncoder().encode("fake-video"),
      },
      fakeWindow,
    );
    await flushMicrotasks();

    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(click).toHaveBeenCalledTimes(1);
    expect(latest().statusText).toMatch(/Downloaded export\.mp4/);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:fake-download");
  });

  it("does not write a save queued behind an earlier one after reopen", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);
    let resolveFetch: (response: Response) => void = () => {};
    const pending = new Promise<Response>((resolve) => {
      resolveFetch = resolve;
    });
    const fetchMock = stubFetch(async () => pending);

    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    await flushMicrotasks();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Queue a second save behind the in-flight PUT, then reopen: the queued
    // save belongs to the dead generation and must never reach fetch.
    dispatchEditorMessage(
      { type: "filmcraft:save", name: "project", bytes: PROJECT_BYTES() },
      fakeWindow,
    );
    act(() => {
      latest().reopen();
    });
    resolveFetch(saveResponse(200, { revision: 9 }));
    await flushMicrotasks();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(latest().state).not.toBe("saved");
  });

  it("ignores ready messages from the wrong origin or source", async () => {
    const editor = makeEditor();
    vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));

    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow, "https://evil.example");
    await flushMicrotasks();
    expect(latest().state).toBe("waiting");
    expect(editor.importFiles).not.toHaveBeenCalled();

    dispatchEditorMessage({ type: "filmcraft:ready" }, {} as Window);
    await flushMicrotasks();
    expect(latest().state).toBe("waiting");
    expect(editor.importFiles).not.toHaveBeenCalled();

    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));
  });

  it("reflects dirty messages in the editing status copy", async () => {
    const editor = makeEditor();
    const { fakeWindow } = await renderToEditing(makeEditSession(), editor);

    dispatchEditorMessage({ type: "filmcraft:dirty", dirty: true }, fakeWindow);
    expect(latest().dirty).toBe(true);
    expect(latest().statusText).toMatch(/Unsaved/);

    dispatchEditorMessage({ type: "filmcraft:dirty", dirty: false }, fakeWindow);
    expect(latest().dirty).toBe(false);
    expect(latest().statusText).not.toMatch(/Unsaved/);
  });

  it("reopen starts a fresh session and remounts the iframe with the new token", async () => {
    const editor = makeEditor();
    const fetchMock = stubMediaFetch();
    const create = vi
      .spyOn(api, "createEditSession")
      .mockResolvedValueOnce(makeEditSession({ token: "token-one" }))
      .mockResolvedValueOnce(makeEditSession({ token: "token-two" }));
    render(<Harness episodeId={EPISODE_ID} />);
    const firstWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, firstWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));
    const firstRoundCalls = editor.importFiles.mock.calls.length;
    expect(firstRoundCalls).toBeGreaterThan(0);
    const firstRoundFetchCalls = fetchMock.mock.calls.length;
    expect(firstRoundFetchCalls).toBeGreaterThan(0);
    for (const url of fetchedUrls(fetchMock)) {
      expect(url).toContain("token=token-one");
    }

    act(() => {
      latest().reopen();
    });
    await waitFor(() => expect(latest().iframeKey).toBe(1));
    const secondWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, secondWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));

    expect(create).toHaveBeenCalledTimes(2);
    expect(editor.importFiles.mock.calls.length).toBeGreaterThan(firstRoundCalls);
    const secondRoundUrls = fetchedUrls(fetchMock).slice(firstRoundFetchCalls);
    expect(secondRoundUrls.length).toBeGreaterThan(0);
    for (const url of secondRoundUrls) {
      expect(url).toContain("token=token-two");
      expect(url).not.toContain("token-one");
    }
  });

  it("creates only one session under StrictMode double effects", async () => {
    const editor = makeEditor();
    const create = vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(
      <StrictMode>
        <Harness episodeId={EPISODE_ID} />
      </StrictMode>,
    );
    const fakeWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));

    expect(create).toHaveBeenCalledTimes(1);
  });

  it("fails without a POST when the episode id is not a UUID", async () => {
    const create = vi.spyOn(api, "createEditSession").mockResolvedValue(makeEditSession());
    render(<Harness episodeId="not-a-uuid" />);

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(create).not.toHaveBeenCalled();
    expect(latest().error).toContain("valid episode");
    expect(latest().canReopen).toBe(true);
  });

  it("ignores a session that resolves after unmount", async () => {
    let resolveSession: (session: EditSession) => void = () => {};
    const deferred = new Promise<EditSession>((resolve) => {
      resolveSession = resolve;
    });
    const editor = makeEditor();
    vi.spyOn(api, "createEditSession").mockReturnValue(deferred);
    const { unmount } = render(<Harness episodeId={EPISODE_ID} />);
    stubIframe(editor);

    unmount();
    resolveSession(makeEditSession());
    await flushMicrotasks();

    expect(editor.importFiles).not.toHaveBeenCalled();
  });
});
