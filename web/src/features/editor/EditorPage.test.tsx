import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { EPISODE_ID, makeEpisode } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { EditorPage } from "./EditorPage";
import type { UseEditorSessionResult } from "./useEditorSession";

const sessionHook = vi.hoisted(() => vi.fn());

const OTHER_EPISODE_ID = "55555555-5555-4555-8555-555555555555";

vi.mock("./useEditorSession", () => ({
  useEditorSession: sessionHook,
}));

function makeSession(overrides: Partial<UseEditorSessionResult> = {}): UseEditorSessionResult {
  return {
    state: "opening",
    statusText: "Opening the editor…",
    warnings: [],
    error: null,
    dirty: false,
    missingMediaCount: 0,
    savedRevision: null,
    canReopen: false,
    bundle: null,
    downloadBundle: vi.fn(),
    reopen: vi.fn(),
    iframeKey: 0,
    iframeRef: { current: null },
    iframeSrc: "/editor/?host=parent",
    ...overrides,
  };
}

type EpisodeDetailFixture = ReturnType<typeof makeEpisode>;

function renderEditorPage({
  session = makeSession(),
  episodeId = EPISODE_ID,
  getEpisode,
}: {
  session?: UseEditorSessionResult;
  episodeId?: string;
  getEpisode?: () => Promise<EpisodeDetailFixture>;
} = {}) {
  sessionHook.mockReturnValue(session);
  const getEpisodeSpy = vi
    .spyOn(api, "getEpisode")
    .mockImplementation(getEpisode ?? (async () => makeEpisode({ title: "Pilot" })));

  const tree = () => (
    <MemoryRouter initialEntries={[`/episodes/${episodeId}/editor`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id/editor" element={<EditorPage />} />
          <Route path="/episodes/:id" element={<p>Episode page</p>} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>
  );

  const result = render(tree());
  return {
    ...result,
    session,
    getEpisodeSpy,
    rerenderEditor: () => result.rerender(tree()),
  };
}

beforeEach(() => {
  sessionHook.mockReset();
  document.title = "";
});

describe("EditorPage rail", () => {
  it("shows the fallback back label while loading, then the real episode name and title", async () => {
    let resolveEpisode: (episode: EpisodeDetailFixture) => void = () => {};
    const pending = new Promise<EpisodeDetailFixture>((resolve) => {
      resolveEpisode = resolve;
    });
    renderEditorPage({ getEpisode: () => pending });

    expect(screen.getByRole("link", { name: /back to episode/i })).toBeVisible();
    expect(document.title).toBe("Editor");

    resolveEpisode(makeEpisode({ title: "Pilot" }));

    expect(await screen.findByRole("link", { name: /back to pilot/i })).toBeVisible();
    await waitFor(() => expect(document.title).toBe("Editor — Pilot"));
    expect(screen.queryByText(EPISODE_ID)).not.toBeInTheDocument();
  });

  it("keeps the fallback label and plain title when the episode fetch fails", async () => {
    renderEditorPage({
      getEpisode: async () => {
        throw new Error("episode unavailable");
      },
    });

    expect(await screen.findByRole("link", { name: /back to episode/i })).toBeVisible();
    await waitFor(() => expect(document.title).toBe("Editor"));
    expect(screen.queryByText(EPISODE_ID)).not.toBeInTheDocument();
  });

  it("announces the opening status and offers no reopen or theme toggle", async () => {
    renderEditorPage();
    await screen.findByRole("link", { name: /back to pilot/i });

    const status = screen.getByText("Opening the editor…");
    expect(status).toHaveAttribute("aria-live", "polite");
    expect(screen.queryByRole("button", { name: /reopen editor/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /theme/i })).not.toBeInTheDocument();
    expect(screen.queryByText("Unsaved changes")).not.toBeInTheDocument();
  });

  it("focuses the sr-only Editor heading on entry", async () => {
    renderEditorPage();
    await screen.findByRole("link", { name: /back to pilot/i });

    const heading = screen.getByRole("heading", { name: "Editor" });
    expect(heading).toHaveAttribute("tabindex", "-1");
    expect(heading).toHaveFocus();
  });

  it("shows the editing status without the dirty mark while clean", async () => {
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Saving creates a new Dossier revision.",
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    expect(screen.getByText("Editing. Saving creates a new Dossier revision.")).toBeVisible();
    expect(screen.queryByText("Unsaved changes")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /reopen editor/i })).not.toBeInTheDocument();
  });

  it("shows the editing status while dirty, with no separate Unsaved badge", async () => {
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Unsaved changes in the editor.",
        dirty: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    expect(screen.getByText("Editing. Unsaved changes in the editor.")).toBeVisible();
    expect(screen.queryByText("Unsaved changes")).not.toBeInTheDocument();
  });

  it("offers Reopen in the saved state with a consequence-spelling label", async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: "saved",
        statusText: "Saved r7. Reopen to load the newest revision.",
        savedRevision: 7,
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    const button = screen.getByRole("button", { name: /Reopen editor/ });
    await user.click(button);
    expect(reopen).toHaveBeenCalledTimes(1);
  });

  it("renders the stale error as a flush strip, with reopen only in the rail", async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: "stale",
        statusText: "Save rejected.",
        error: "Saved elsewhere. Nothing was written. Reopen to load the newest revision.",
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Saved elsewhere. Nothing was written.");

    expect(within(alert).queryByRole("button", { name: /reopen editor/i })).not.toBeInTheDocument();
    await user.click(
      screen.getByRole("button", { name: /reopen editor to load the newest revision/i }),
    );
    expect(reopen).toHaveBeenCalledTimes(1);
    // The rail alone carries the action, at its right edge.
    expect(screen.getAllByRole("button", { name: /reopen editor/i })).toHaveLength(1);
  });

  it.each([
    ["expired", "Nothing was written. Reopen to try again."],
    ["failed", "boom"],
  ] as const)("offers reopen in the %s state with its error strip", async (state, error) => {
    renderEditorPage({
      session: makeSession({
        state,
        statusText:
          state === "failed" ? "Could not open the editor." : "This editor session has expired.",
        error,
        canReopen: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    expect(screen.getByRole("alert")).toHaveTextContent(error);
    expect(screen.getAllByRole("button", { name: /reopen editor/i })).toHaveLength(1);
  });

  it("renders hook warnings as flush warning strips under the rail", async () => {
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Saving creates a new Dossier revision.",
        warnings: ["The project opened with 2 missing media files."],
        missingMediaCount: 2,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    const warning = screen.getByRole("status");
    expect(warning).toHaveAttribute("data-tone", "warning");
    expect(warning).toHaveTextContent("2 missing media files");
  });
});

describe("EditorPage stage", () => {
  it("mounts the editor iframe with the bridge permissions and a descriptive title", async () => {
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Saving creates a new Dossier revision.",
      }),
    });

    const iframe = await screen.findByTitle("FilmCraft editor — Pilot");
    expect(iframe).toHaveAttribute("src", "/editor/?host=parent");
    expect(iframe).toHaveAttribute("allow", "fullscreen; clipboard-read; clipboard-write");
    expect(iframe).toHaveAttribute("allowfullscreen");
  });

  // The fade-in latch itself is a class-only signal, so it is no longer
  // asserted directly; what remains pinned is the underlying behaviour:
  // the same iframe node is retained across a generation's state changes
  // (including a later failure), and a generation bump remounts it.
  it("keeps the same iframe node across ready and later states, and remounts on reopen", async () => {
    const session = makeSession({
      state: "waiting",
      statusText: "Waiting for the editor…",
    });
    const { rerenderEditor } = renderEditorPage({ session });

    const iframe = await screen.findByTitle("FilmCraft editor — Pilot");

    // filmcraft:ready resolves the wait; the hook moves to importing.
    session.state = "importing";
    session.statusText = "Loading file 1 of 3: a.mp4…";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(iframe);

    session.state = "editing";
    session.statusText = "Editing. Saving creates a new Dossier revision.";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(iframe);

    // A failure after ready does not remount the iframe.
    session.state = "failed";
    session.statusText = "The editor failed.";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(iframe);

    // Reopen: the hook bumps the generation key before its snapshot resets
    // through opening/waiting, so a fresh iframe node must appear and be
    // retained through the pre-ready states.
    session.iframeKey = 1;
    session.state = "saved";
    rerenderEditor();
    const reopened = screen.getByTitle("FilmCraft editor — Pilot");
    expect(reopened).not.toBe(iframe);

    session.state = "opening";
    session.statusText = "Opening the editor…";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(reopened);

    session.state = "waiting";
    session.statusText = "Waiting for the editor…";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(reopened);

    session.state = "importing";
    session.statusText = "Loading file 1 of 3: a.mp4…";
    rerenderEditor();
    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(reopened);
  });

  it("keeps the same iframe node when the editor fails before ready", async () => {
    const session = makeSession({
      state: "waiting",
      statusText: "Waiting for the editor…",
    });
    const { rerenderEditor } = renderEditorPage({ session });

    const iframe = await screen.findByTitle("FilmCraft editor — Pilot");

    session.state = "failed";
    session.statusText = "Could not open the editor.";
    session.error = "The editor did not become ready in time.";
    rerenderEditor();

    expect(screen.getByTitle("FilmCraft editor — Pilot")).toBe(iframe);
  });

  it("remounts a fresh iframe when navigating to another episode editor without unmounting", async () => {
    const user = userEvent.setup();
    // Both episodes report the same numeric generation (0): only the
    // episode+generation key distinguishes the two editors, so reusing the
    // first iframe node (or capturing its saves under the second episode's
    // session) would fail here.
    const sessionA = makeSession({
      state: "editing",
      statusText: "Editing. Saving creates a new Dossier revision.",
      iframeRef: { current: null },
    });
    const sessionB = makeSession({
      state: "waiting",
      statusText: "Waiting for the editor…",
      iframeRef: { current: null },
    });
    sessionHook.mockImplementation((episodeId: string | null | undefined) =>
      episodeId === OTHER_EPISODE_ID ? sessionB : sessionA,
    );
    vi.spyOn(api, "getEpisode").mockImplementation(async () => makeEpisode({ title: "Pilot" }));

    const tree = () => (
      <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/editor`]}>
        <ReactRouterUiProvider>
          <Routes>
            <Route path="/episodes/:id/editor" element={<EditorPage />} />
          </Routes>
          <Link to={`/episodes/${OTHER_EPISODE_ID}/editor`}>Open other episode editor</Link>
        </ReactRouterUiProvider>
      </MemoryRouter>
    );
    const view = render(tree());

    const first = await screen.findByTitle("FilmCraft editor — Pilot");
    expect(sessionA.iframeRef.current).toBe(first);
    expect(sessionHook).toHaveBeenCalledWith(EPISODE_ID);

    await user.click(screen.getByRole("link", { name: "Open other episode editor" }));

    const second = screen.getByTitle("FilmCraft editor — Pilot");
    expect(second).not.toBe(first);
    // The new episode's session owns the fresh iframe; the old editor is
    // detached, so a save from it cannot be captured under B's session.
    expect(sessionHook).toHaveBeenCalledWith(OTHER_EPISODE_ID);
    expect(sessionA.iframeRef.current).toBeNull();
    expect(sessionB.iframeRef.current).toBe(second);

    // Merged from the former standalone generation-remount test: bumping
    // the session generation (reopen) remounts the iframe under the same
    // episode, and the new session ref owns the fresh node.
    sessionB.iframeKey = 1;
    view.rerender(tree());
    const third = screen.getByTitle("FilmCraft editor — Pilot");
    expect(third).not.toBe(second);
    expect(sessionB.iframeRef.current).toBe(third);
    expect(sessionA.iframeRef.current).toBeNull();
  });
});

describe("EditorPage leaving", () => {
  it("confirms before leaving while dirty and stays put when declined", async () => {
    const user = userEvent.setup();
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Unsaved changes in the editor.",
        dirty: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    await user.click(screen.getByRole("link", { name: /back to pilot/i }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Leave the editor?")).toBeInTheDocument();
    expect(
      within(dialog).getByText(/Unsaved changes in the editor will be lost/),
    ).toBeInTheDocument();
    // Least-destructive initial focus: the cancel action, not Discard.
    expect(within(dialog).getByRole("button", { name: "Keep editing" })).toHaveFocus();
    expect(screen.queryByText("Episode page")).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Keep editing" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(screen.queryByText("Episode page")).not.toBeInTheDocument();
    expect(screen.getByText("Editing. Unsaved changes in the editor.")).toBeVisible();
  });

  it("leaves while dirty after confirmation", async () => {
    const user = userEvent.setup();
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Unsaved changes in the editor.",
        dirty: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    await user.click(screen.getByRole("link", { name: /back to pilot/i }));

    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Discard changes" }));
    expect(await screen.findByText("Episode page")).toBeVisible();
  });

  it("leaves without confirming while clean", async () => {
    const user = userEvent.setup();
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Saving creates a new Dossier revision.",
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    await user.click(screen.getByRole("link", { name: /back to pilot/i }));

    expect(await screen.findByText("Episode page")).toBeVisible();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("does not reopen while dirty when the confirmation is declined", async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: "saved",
        statusText: "Saved r7. Reopen to load the newest revision.",
        savedRevision: 7,
        dirty: true,
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    await user.click(screen.getByRole("button", { name: /Reopen editor/ }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Reopen the editor?")).toBeInTheDocument();
    expect(
      within(dialog).getByText(/Unsaved changes in the editor will be discarded/),
    ).toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Keep editing" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(reopen).not.toHaveBeenCalled();
  });

  it("reopens while dirty after confirmation", async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: "saved",
        statusText: "Saved r7. Reopen to load the newest revision.",
        savedRevision: 7,
        dirty: true,
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    await user.click(screen.getByRole("button", { name: /Reopen editor/ }));

    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Discard changes and reopen" }));
    expect(reopen).toHaveBeenCalledTimes(1);
  });

  it("re-pushes the editor URL and stays on popstate while dirty when declined", async () => {
    const user = userEvent.setup();
    window.history.pushState(null, "", `/episodes/${EPISODE_ID}/editor`);
    const editorUrl = window.location.href;
    const pushState = vi.spyOn(window.history, "pushState");
    const back = vi.spyOn(window.history, "back").mockImplementation(() => {});
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Unsaved changes in the editor.",
        dirty: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    window.dispatchEvent(new PopStateEvent("popstate"));

    expect(pushState).toHaveBeenCalledWith(null, "", editorUrl);
    const dialog = await screen.findByRole("dialog");
    expect(back).not.toHaveBeenCalled();

    await user.click(within(dialog).getByRole("button", { name: "Keep editing" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(back).not.toHaveBeenCalled();
    expect(screen.getByText("Editing. Unsaved changes in the editor.")).toBeVisible();
    expect(screen.queryByText("Episode page")).not.toBeInTheDocument();
  });

  it("navigates back once on popstate while dirty after confirmation, letting that popstate through", async () => {
    const user = userEvent.setup();
    window.history.pushState(null, "", `/episodes/${EPISODE_ID}/editor`);
    const editorUrl = window.location.href;
    const pushState = vi.spyOn(window.history, "pushState");
    const back = vi.spyOn(window.history, "back").mockImplementation(() => {});
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Unsaved changes in the editor.",
        dirty: true,
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    window.dispatchEvent(new PopStateEvent("popstate"));

    expect(pushState).toHaveBeenCalledWith(null, "", editorUrl);
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Discard changes" }));
    expect(back).toHaveBeenCalledTimes(1);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    // The confirming navigation's own popstate passes through suppressed:
    // no second dialog, re-push, or back.
    window.dispatchEvent(new PopStateEvent("popstate"));

    expect(pushState).toHaveBeenCalledTimes(1);
    expect(back).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("leaves popstate untouched while clean", async () => {
    const pushState = vi.spyOn(window.history, "pushState");
    const back = vi.spyOn(window.history, "back").mockImplementation(() => {});
    renderEditorPage({
      session: makeSession({
        state: "editing",
        statusText: "Editing. Saving creates a new Dossier revision.",
      }),
    });
    await screen.findByRole("link", { name: /back to pilot/i });

    window.dispatchEvent(new PopStateEvent("popstate"));

    expect(pushState).not.toHaveBeenCalled();
    expect(back).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByText("Editing. Saving creates a new Dossier revision.")).toBeVisible();
  });
});
describe("EditorPage invalid episode id", () => {
  it("renders the plain-language error state without calling the API or mounting the editor", async () => {
    const { getEpisodeSpy } = renderEditorPage({ episodeId: "not-a-uuid" });

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/valid episode/);
    expect(getEpisodeSpy).not.toHaveBeenCalled();
    expect(screen.queryByTitle(/FilmCraft editor/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /reopen editor/i })).not.toBeInTheDocument();

    const back = screen.getByRole("link", { name: /back to episode/i });
    expect(back).toHaveAttribute("href", "/episodes/not-a-uuid");
    await waitFor(() => expect(document.title).toBe("Editor"));
  });
});

describe("EditorPage desktop bundle action", () => {
  it("shows the bundle size and downloads it from a live session", async () => {
    const user = userEvent.setup();
    const downloadBundle = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: "editing",
        bundle: { sizeBytes: 30_000_000_000, files: 3 },
        downloadBundle,
      }),
    });

    const button = await screen.findByRole("button", {
      name: /download for desktop editing \(30\.0 gb\)/i,
    });
    expect(button).toBeVisible();
    expect(button).toHaveAttribute(
      "title",
      expect.stringContaining("head project plus 3 files (30.0 GB)"),
    );

    await user.click(button);
    expect(downloadBundle).toHaveBeenCalledTimes(1);
  });

  it("offers no bundle before the session states its size", async () => {
    const { unmount } = renderEditorPage({ session: makeSession({ state: "opening" }) });

    expect(
      screen.queryByRole("button", { name: /download for desktop editing/i }),
    ).not.toBeInTheDocument();
    unmount();
  });

  it("withdraws the bundle once a save moved the head on", async () => {
    renderEditorPage({
      session: makeSession({
        state: "saved",
        bundle: { sizeBytes: 30_000_000_000, files: 3 },
      }),
    });

    await screen.findByRole("link", { name: /back to pilot/i });
    expect(
      screen.queryByRole("button", { name: /download for desktop editing/i }),
    ).not.toBeInTheDocument();
  });
});

describe("EditorPage render and export actions", () => {
  it("queues stills and export jobs for the head revision while editing", async () => {
    const user = userEvent.setup();
    const listRevisions = vi
      .spyOn(api, "listEditRevisions")
      .mockResolvedValue({ items: [{ revision: 7 }], total: 1, limit: 5, offset: 0 } as never);
    const enqueue = vi.spyOn(api, "enqueueJob").mockResolvedValue({ id: "job-1" } as never);
    renderEditorPage({ session: makeSession({ state: "editing" }) });

    await user.click(await screen.findByRole("button", { name: "Render stills" }));
    await waitFor(() => expect(screen.getByText(/Rendering stills queued/)).toBeVisible());
    expect(listRevisions).toHaveBeenCalledWith(EPISODE_ID, 1);
    expect(enqueue).toHaveBeenCalledWith("filmcraft_render", EPISODE_ID, { revision: 7 });

    await user.click(screen.getByRole("button", { name: "Export video" }));
    await waitFor(() => expect(screen.getByText(/Export queued/)).toBeVisible());
    expect(enqueue).toHaveBeenLastCalledWith("filmcraft_export", EPISODE_ID, { revision: 7 });
  });

  it("explains when no revision exists yet", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listEditRevisions").mockResolvedValue({
      items: [],
      total: 0,
      limit: 5,
      offset: 0,
    } as never);
    renderEditorPage({ session: makeSession({ state: "editing" }) });

    await user.click(await screen.findByRole("button", { name: "Render stills" }));
    expect(await screen.findByText(/Save the project in the editor first/)).toBeVisible();
  });
});
