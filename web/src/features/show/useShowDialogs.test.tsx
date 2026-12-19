import { act, renderHook, waitFor } from "@testing-library/react";
import { HttpResponse, http } from "msw";
import type { ChangeEvent, ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Season } from "../../api/types";
import { EPISODE_ID, makeEpisode, makeSeason, SEASON_ID, SHOW_ID } from "../../test/fixtures";
import { createTestQueryClient, TestQueryProvider } from "../../test/query";
import { installMockXhr, serveShowResourcesApi } from "../../test/resources-api";
import { server, useFetchFormDataSerializer } from "../../test/server";
import { initialShowDialogsState, showDialogsReducer, useShowDialogs } from "./useShowDialogs";

const OPERATOR_CAP = { upload_max_bytes: 16 * 1024 ** 3, upload_max_files: 42 };
const FILE = new File(["audio"], "ep.wav", { type: "audio/wav" });
const OTHER_FILE = new File(["audio"], "ep2.wav", { type: "audio/wav" });

/** Minimal change event carrying files through a real input target. */
function changeEvent(files: File[]): ChangeEvent<HTMLInputElement> {
  const input = document.createElement("input");
  Object.defineProperty(input, "files", { value: files, configurable: true });
  return { target: input } as unknown as ChangeEvent<HTMLInputElement>;
}

/** Mock the dialog's best-effort operator fetch. */
function serveOperatorCap(cap = OPERATOR_CAP) {
  server.use(http.get("/api/settings/operator", () => HttpResponse.json(cap)));
}

function renderDialogs(client = createTestQueryClient()) {
  const reload = vi.fn().mockResolvedValue(undefined);
  const navigate = vi.fn();
  const view = renderHook(() => useShowDialogs({ showId: SHOW_ID, reload, navigate }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <TestQueryProvider client={client}>{children}</TestQueryProvider>
    ),
  });
  return { ...view, reload, navigate, client };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("showDialogsReducer", () => {
  it("opening the upload dialog only flips open; closing resets the draft and duplicate notice", () => {
    let state = showDialogsReducer(initialShowDialogsState, { type: "upload/open" });
    state = showDialogsReducer(state, { type: "upload/title", value: "Episode 1" });
    state = showDialogsReducer(state, { type: "upload/season", value: "__new__" });
    state = showDialogsReducer(state, { type: "upload/newSeasonName", value: "Season 7" });
    state = showDialogsReducer(state, { type: "upload/filesSelected", files: [FILE] });
    state = showDialogsReducer(state, { type: "upload/start" });
    state = showDialogsReducer(state, { type: "upload/progress", progress: 37 });
    state = showDialogsReducer(state, { type: "upload/error", message: "boom" });
    state = showDialogsReducer(state, {
      type: "upload/duplicate",
      notice: { id: EPISODE_ID, title: "Pilot" },
    });

    const reopened = showDialogsReducer(state, { type: "upload/open" });
    expect(reopened.upload.open).toBe(true);
    expect(reopened.upload.title).toBe("Episode 1");
    expect(reopened.upload.season).toBe("__new__");
    expect(reopened.upload.newSeasonName).toBe("Season 7");
    expect(reopened.upload.files).toEqual([FILE]);
    expect(reopened.upload.error).toBe("boom");
    expect(reopened.upload.duplicate).toEqual({ id: EPISODE_ID, title: "Pilot" });

    const closed = showDialogsReducer(state, { type: "upload/close" });
    expect(closed.upload).toMatchObject({
      open: false,
      title: "",
      season: "",
      newSeasonName: "",
      files: [],
      error: null,
      duplicate: null,
    });
    // Today the page's close handler does not touch the in-flight flags; the
    // submit finally block owns them.
    expect(closed.upload.saving).toBe(true);
    expect(closed.upload.progress).toBe(37);
  });

  it("clears files on a rejection action and accepts the next valid selection", () => {
    let state = showDialogsReducer(initialShowDialogsState, {
      type: "upload/filesSelected",
      files: [FILE],
    });
    state = showDialogsReducer(state, { type: "upload/error", message: "old error" });

    state = showDialogsReducer(state, {
      type: "upload/filesRejected",
      message: "That selection has 43 files; one upload accepts at most 42.",
    });
    expect(state.upload.files).toEqual([]);
    expect(state.upload.error).toBe("That selection has 43 files; one upload accepts at most 42.");

    state = showDialogsReducer(state, { type: "upload/filesSelected", files: [OTHER_FILE] });
    expect(state.upload.files).toEqual([OTHER_FILE]);
    expect(state.upload.error).toBeNull();
  });

  it("tracks the upload submit flags and progress", () => {
    let state = showDialogsReducer(initialShowDialogsState, {
      type: "upload/error",
      message: "old error",
    });
    state = showDialogsReducer(state, { type: "upload/start" });
    expect(state.upload.saving).toBe(true);
    expect(state.upload.error).toBeNull();

    state = showDialogsReducer(state, { type: "upload/progress", progress: 0 });
    expect(state.upload.progress).toBe(0);
    state = showDialogsReducer(state, { type: "upload/progress", progress: 64 });
    expect(state.upload.progress).toBe(64);

    state = showDialogsReducer(state, { type: "upload/finish" });
    expect(state.upload.saving).toBe(false);
    expect(state.upload.progress).toBeNull();
  });

  it("opens and closes the new-season dialog, refusing to close in flight", () => {
    let state = showDialogsReducer(initialShowDialogsState, { type: "newSeason/open" });
    expect(state.newSeason).toEqual({ open: true, name: "", error: null, creating: false });
    state = showDialogsReducer(state, { type: "newSeason/name", value: "Season 9" });
    state = showDialogsReducer(state, { type: "newSeason/error", message: "already exists" });
    state = showDialogsReducer(state, { type: "newSeason/start" });

    expect(showDialogsReducer(state, { type: "newSeason/close" }).newSeason.open).toBe(true);

    state = showDialogsReducer(state, { type: "newSeason/finish" });
    state = showDialogsReducer(state, { type: "newSeason/close" });
    expect(state.newSeason).toEqual({ open: false, name: "", error: null, creating: false });
  });

  it("opens rename pre-filled and closes it only when idle", () => {
    const season = makeSeason();
    let state = showDialogsReducer(initialShowDialogsState, { type: "rename/open", season });
    expect(state.rename).toEqual({ season, name: season.name, error: null, renaming: false });
    state = showDialogsReducer(state, { type: "rename/error", message: "already exists" });
    state = showDialogsReducer(state, { type: "rename/start" });

    expect(showDialogsReducer(state, { type: "rename/close" }).rename.season).toBe(season);

    state = showDialogsReducer(state, { type: "rename/finish" });
    state = showDialogsReducer(state, { type: "rename/close" });
    expect(state.rename).toEqual({ season: null, name: "", error: null, renaming: false });
  });

  it("opens delete with a cleared error and closes it only when idle", () => {
    const season = makeSeason();
    let state = showDialogsReducer(initialShowDialogsState, { type: "delete/open", season });
    expect(state.delete).toEqual({ season, deleting: false, error: null });
    state = showDialogsReducer(state, { type: "delete/error", message: "boom" });
    state = showDialogsReducer(state, { type: "delete/start" });

    expect(showDialogsReducer(state, { type: "delete/close" }).delete.season).toBe(season);

    state = showDialogsReducer(state, { type: "delete/finish" });
    state = showDialogsReducer(state, { type: "delete/close" });
    expect(state.delete).toEqual({ season: null, deleting: false, error: null });
  });
});

describe("useShowDialogs", () => {
  it("requests the operator cap when the upload dialog opens and exposes it", async () => {
    serveShowResourcesApi();
    serveOperatorCap();
    const { result } = renderDialogs();

    act(() => result.current.openUpload());

    await waitFor(() => expect(result.current.uploadCap).toEqual(OPERATOR_CAP));
  });

  it("creates the season first, uploads with its id and prepends it to the seasons cache", async () => {
    const season7 = makeSeason({ name: "Season 7" });
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [makeEpisode()] });
    serveOperatorCap();
    useFetchFormDataSerializer();
    const client = createTestQueryClient();
    client.setQueryData(QUERY_KEYS.shows.seasons(SHOW_ID), [season7]);
    const { result } = renderDialogs(client);

    act(() => result.current.openUpload());
    await waitFor(() => expect(result.current.uploadCap).not.toBeNull());
    act(() => {
      result.current.setUploadSeason("__new__");
      result.current.setUploadNewSeasonName("Season 11");
      result.current.chooseFiles(changeEvent([FILE]));
    });
    await act(async () => {
      await result.current.submitUpload();
    });

    expect(state.requestOrder).toEqual(["createSeason", "uploadEpisode"]);
    const created = state.seasons.find((season) => season.name === "Season 11");
    expect(created).toBeDefined();
    expect(state.uploads).toHaveLength(1);
    expect(state.uploads[0].season_id).toBe(created?.id);
    const cached = client.getQueryData<Season[]>(QUERY_KEYS.shows.seasons(SHOW_ID));
    expect(cached?.map((season) => season.id)).toContain(created?.id);
  });

  it("rejects an over-cap selection through chooseFiles, using the operator cap", async () => {
    serveShowResourcesApi();
    serveOperatorCap();
    const { result } = renderDialogs();

    act(() => result.current.openUpload());
    await waitFor(() => expect(result.current.uploadCap).toEqual(OPERATOR_CAP));

    const tooMany = Array.from(
      { length: OPERATOR_CAP.upload_max_files + 1 },
      (_, index) => new File(["audio"], `ep-${index}.wav`, { type: "audio/wav" }),
    );
    act(() => result.current.chooseFiles(changeEvent(tooMany)));

    expect(result.current.state.upload.files).toEqual([]);
    expect(result.current.state.upload.error).toBe(
      `That selection has ${OPERATOR_CAP.upload_max_files + 1} files; one upload accepts at most ${OPERATOR_CAP.upload_max_files}.`,
    );

    act(() => result.current.chooseFiles(changeEvent([FILE])));
    expect(result.current.state.upload.files).toEqual([FILE]);
    expect(result.current.state.upload.error).toBeNull();
  });

  it("keeps the dialog closed with a duplicate notice and does not navigate", async () => {
    const state = serveShowResourcesApi({
      seasons: [makeSeason({ name: "Season 7" })],
      episodes: [makeEpisode({ title: "Pilot" })],
      duplicateUpload: true,
    });
    serveOperatorCap();
    useFetchFormDataSerializer();
    const { result, navigate } = renderDialogs();

    act(() => result.current.openUpload());
    await waitFor(() => expect(result.current.uploadCap).not.toBeNull());
    act(() => {
      result.current.setUploadSeason(SEASON_ID);
      result.current.chooseFiles(changeEvent([FILE]));
    });
    await act(async () => {
      await result.current.submitUpload();
    });

    expect(result.current.state.upload.duplicate).toEqual({ id: EPISODE_ID, title: "Pilot" });
    expect(result.current.state.upload.open).toBe(false);
    expect(navigate).not.toHaveBeenCalled();
    expect(state.uploads).toHaveLength(1);
  });

  it("reuses the season created by a failed upload instead of creating it again", async () => {
    const state = serveShowResourcesApi({ uploadFailsOnce: true });
    serveOperatorCap();
    useFetchFormDataSerializer();
    const { result } = renderDialogs();

    act(() => result.current.openUpload());
    await waitFor(() => expect(result.current.uploadCap).not.toBeNull());
    act(() => {
      result.current.setUploadSeason("__new__");
      result.current.setUploadNewSeasonName("Season 12");
      result.current.chooseFiles(changeEvent([FILE]));
    });
    await act(async () => {
      await result.current.submitUpload();
    });
    expect(result.current.state.upload.error).not.toBeNull();
    const createdId = result.current.state.upload.season;
    expect(createdId).not.toBe("__new__");

    await act(async () => {
      await result.current.submitUpload();
    });

    expect(state.seasonCreations).toEqual(["Season 12"]);
    expect(state.uploads).toHaveLength(2);
    expect(state.uploads[1].season_id).toBe(createdId);
    expect(result.current.state.upload.error).toBeNull();
  });

  it("creates, renames and deletes seasons through the api and reloads", async () => {
    const season7 = makeSeason({ name: "Season 7" });
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [makeEpisode()] });
    const { result, reload } = renderDialogs();

    act(() => result.current.openNewSeason());
    act(() => result.current.setNewSeasonName("Season 9"));
    await act(async () => {
      await result.current.submitNewSeason();
    });
    expect(state.seasonCreations).toEqual(["Season 9"]);
    expect(reload).toHaveBeenCalledTimes(1);

    act(() => result.current.openRenameSeason(season7));
    expect(result.current.state.rename.name).toBe("Season 7");
    act(() => result.current.setRenameName("Season Seven"));
    await act(async () => {
      await result.current.submitRenameSeason();
    });
    expect(state.seasonRenames).toEqual([{ seasonId: SEASON_ID, name: "Season Seven" }]);
    expect(reload).toHaveBeenCalledTimes(2);

    act(() => result.current.openDeleteSeason(season7));
    await act(async () => {
      await result.current.confirmDeleteSeason();
    });
    expect(state.seasonDeletes).toEqual([SEASON_ID]);
    expect(reload).toHaveBeenCalledTimes(3);
  });

  it("aborts an in-flight upload when dismissed and surfaces the cancellation", async () => {
    serveShowResourcesApi({ seasons: [makeSeason({ name: "Season 7" })] });
    serveOperatorCap();
    const xhr = installMockXhr();
    const { result } = renderDialogs();

    act(() => result.current.openUpload());
    await waitFor(() => expect(result.current.uploadCap).not.toBeNull());
    act(() => {
      result.current.setUploadSeason(SEASON_ID);
      result.current.chooseFiles(changeEvent([FILE]));
    });

    let pending: Promise<void> = Promise.resolve();
    act(() => {
      pending = result.current.submitUpload();
    });
    expect(xhr.records).toHaveLength(1);

    act(() => result.current.closeUpload(false));
    await act(async () => {
      await pending;
    });

    expect(result.current.state.upload.open).toBe(true);
    expect(result.current.state.upload.saving).toBe(false);
    expect(result.current.state.upload.error).toBe("Upload cancelled.");
  });
});
