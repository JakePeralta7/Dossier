import { act, render, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from "vitest";
import { ApiError, api } from "../../api/client";
import type { EditSession } from "../../api/types";
import { EPISODE_ID, makeEditSession } from "../../test/fixtures";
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
  importUrl: Mock<(url: string, name: string) => Promise<FilmCraftImportResult | void>>;
  openProject: Mock<(url: string) => Promise<unknown>>;
} {
  const importUrl = vi.fn(async (_url: string, name: string) => ({
    paths: [`/files/${name}`],
    errors: [] as string[],
  }));
  const openProject = vi.fn(async () => ({ missingMedia: 0 }));
  return {
    importUrl: (overrides.importUrl ?? importUrl) as unknown as Mock<
      (url: string, name: string) => Promise<FilmCraftImportResult | void>
    >,
    openProject: (overrides.openProject ?? openProject) as unknown as Mock<
      (url: string) => Promise<unknown>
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
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(URL, "createObjectURL");
  Reflect.deleteProperty(URL, "revokeObjectURL");
});

describe("useEditorSession", () => {
  it("retries a ProxiesPreparing 409 after retry_after_s, then edits", async () => {
    vi.useFakeTimers();
    const editor = makeEditor();
    const create = vi
      .spyOn(api, "createEditSession")
      .mockRejectedValueOnce(
        new ApiError(409, "preparing", {
          code: "ProxiesPreparing",
          detail: "Browser proxies are being prepared.",
          job_id: "12345678-1234-4234-8234-123456789abc",
          retry_after_s: 5,
        }),
      )
      .mockResolvedValueOnce(makeEditSession());
    render(<Harness episodeId={EPISODE_ID} />);
    const fakeWindow = stubIframe(editor);

    await flushMicrotasks();
    expect(latest().state).toBe("preparing");
    expect(latest().statusText).toMatch(/Retrying in 5/);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(create).toHaveBeenCalledTimes(2);
    expect(latest().state).toBe("waiting");

    dispatchEditorMessage({ type: "filmcraft:ready" }, fakeWindow);
    await flushMicrotasks();
    expect(latest().state).toBe("editing");
    expect(editor.importUrl).toHaveBeenCalledTimes(3);
  });

  it("stops with reopen guidance when preparing exceeds the wait cap", async () => {
    const create = vi.spyOn(api, "createEditSession").mockRejectedValue(
      new ApiError(409, "preparing", {
        code: "ProxiesPreparing",
        detail: "Browser proxies are being prepared.",
        job_id: "12345678-1234-4234-8234-123456789abc",
        retry_after_s: 601,
      }),
    );
    render(<Harness episodeId={EPISODE_ID} />);
    stubIframe(makeEditor());

    await waitFor(() => expect(latest().state).toBe("failed"));
    expect(latest().error).toContain("still being prepared");
    expect(latest().canReopen).toBe(true);
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("imports media then resources in order and warns on conflicts and invalid entries", async () => {
    const editor = makeEditor();
    const session = makeEditSession({
      resources: [
        { name: "logo.png", url: "/edit/resources/logo.png", kind: "image", id: "rid-1" },
        { name: "a.mp4", url: "/edit/resources/a.mp4", kind: "image", id: "rid-2" },
        { name: "broken" } as EditSession["resources"][number],
      ],
    });
    await renderToEditing(session, editor);

    const names = editor.importUrl.mock.calls.map((call) => call[1]);
    expect(names).toEqual(["a.mp4", "b.wav", "logo.png"]);
    for (const [url] of editor.importUrl.mock.calls) {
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
    // The project itself is opened through the token-appended URL.
    expect(editor.openProject).toHaveBeenCalledWith(
      `/api/episodes/${EPISODE_ID}/edit/project?browser=1&token=test-token`,
    );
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
      importUrl: vi.fn(async () => {
        throw new Error("engine refused: bad moov token=super-secret");
      }) as unknown as FilmCraftEditorApi["importUrl"],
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

  it("retries a transient import failure once", async () => {
    const importUrl = vi
      .fn(async (_url: string, name: string) => ({
        paths: [`/files/${name}`],
        errors: [] as string[],
      }))
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const editor = makeEditor({
      importUrl: importUrl as unknown as FilmCraftEditorApi["importUrl"],
    });
    await renderToEditing(makeEditSession(), editor);

    expect(latest().state).toBe("editing");
    // First file: one failed attempt + one retry; remaining files once each.
    expect(importUrl).toHaveBeenCalledTimes(4);
  });

  it("surfaces the editor's import errors, token-scrubbed", async () => {
    const editor = makeEditor({
      importUrl: vi.fn(async (_url: string, name: string) => ({
        paths: [`/files/${name}`],
        errors: ["engine said no: unsupported stream token=super-secret"],
      })) as unknown as FilmCraftEditorApi["importUrl"],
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
    expect(editor.importUrl).not.toHaveBeenCalled();

    dispatchEditorMessage({ type: "filmcraft:ready" }, {} as Window);
    await flushMicrotasks();
    expect(latest().state).toBe("waiting");
    expect(editor.importUrl).not.toHaveBeenCalled();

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
    const create = vi
      .spyOn(api, "createEditSession")
      .mockResolvedValueOnce(makeEditSession({ token: "token-one" }))
      .mockResolvedValueOnce(makeEditSession({ token: "token-two" }));
    render(<Harness episodeId={EPISODE_ID} />);
    const firstWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, firstWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));
    const firstRoundCalls = editor.importUrl.mock.calls.length;
    expect(firstRoundCalls).toBeGreaterThan(0);

    act(() => {
      latest().reopen();
    });
    await waitFor(() => expect(latest().iframeKey).toBe(1));
    const secondWindow = stubIframe(editor);
    await waitFor(() => expect(latest().state).toBe("waiting"));
    dispatchEditorMessage({ type: "filmcraft:ready" }, secondWindow);
    await waitFor(() => expect(latest().state).toBe("editing"));

    expect(create).toHaveBeenCalledTimes(2);
    const secondRoundUrls = editor.importUrl.mock.calls
      .slice(firstRoundCalls)
      .map((call) => call[0] as string);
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

    expect(editor.importUrl).not.toHaveBeenCalled();
  });
});
