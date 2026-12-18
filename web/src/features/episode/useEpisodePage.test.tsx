import type { QueryClient } from "@tanstack/react-query";
import { act, renderHook, screen, waitFor } from "@testing-library/react";
import { HttpResponse, http } from "msw";
import type { ReactNode } from "react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { QUERY_KEYS } from "../../api/query-keys";
import type { EpisodeDetail, FaceTrack, Job, Season, SpeakerTurn } from "../../api/types";
import {
  EPISODE_ID,
  makeEpisode,
  makeJob,
  makeSeason,
  makeSource,
  NEW_EPISODE_ID,
  SEASON_ID,
  SHOW_ID,
} from "../../test/fixtures";
import { createTestQueryClient, TestQueryProvider } from "../../test/query";
import { server } from "../../test/server";
import { useEpisodePage } from "./useEpisodePage";

const ANGLE_ID = "src-angle";
const ANGLE2_ID = "src-angle-2";

interface JobPage {
  items: Job[];
  total: number;
  limit: number;
  offset: number;
}

function jobsPage(jobs: Job[]): JobPage {
  return { items: jobs, total: jobs.length, limit: 100, offset: 0 };
}

interface ServeOptions {
  episode?: EpisodeDetail;
  episodesById?: Record<string, EpisodeDetail>;
  jobs?: Job[];
  seasons?: Season[];
  tracks?: FaceTrack[];
  turns?: SpeakerTurn[];
  episodeFails?: boolean;
  exportFails?: boolean;
  buildFails?: boolean;
  ingestFails?: boolean;
  moveFails?: boolean;
  kindFails?: boolean;
  deleteFails?: boolean;
}

function serveEpisodeApi({
  episode = makeEpisode(),
  episodesById = {},
  jobs = [],
  seasons = [],
  tracks = [],
  turns = [],
  episodeFails = false,
  exportFails = false,
  buildFails = false,
  ingestFails = false,
  moveFails = false,
  kindFails = false,
  deleteFails = false,
}: ServeOptions = {}) {
  const liveJobs = [...jobs];
  const episodeGets: string[] = [];
  const exports: string[] = [];
  const builds: string[] = [];
  const ingests: string[] = [];
  const enqueues: { kind: string; episodeId: string }[] = [];
  const moves: unknown[] = [];
  const kinds: { sourceId: string; kind: string }[] = [];
  const deletes: string[] = [];

  server.use(
    http.get("/api/episodes/:id", ({ params }) => {
      const id = String(params.id);
      episodeGets.push(id);
      if (episodeFails) {
        return HttpResponse.json(
          { code: "ServerError", detail: "episode exploded" },
          { status: 500 },
        );
      }
      return HttpResponse.json(episodesById[id] ?? episode);
    }),
    http.get("/api/shows/:showId/seasons", () => HttpResponse.json(seasons)),
    http.get("/api/episodes/:id/tracks", () =>
      HttpResponse.json({ items: tracks, total: tracks.length, limit: 500, offset: 0 }),
    ),
    http.get("/api/episodes/:id/turns", () =>
      HttpResponse.json({ items: turns, total: turns.length, limit: 500, offset: 0 }),
    ),
    http.get("/api/jobs", () =>
      HttpResponse.json({
        items: liveJobs,
        total: liveJobs.length,
        limit: 100,
        offset: 0,
      }),
    ),
    http.post("/api/jobs", async ({ request }) => {
      const body = (await request.json()) as {
        kind: string;
        episode_id: string;
        params: Record<string, unknown>;
      };
      enqueues.push({ kind: body.kind, episodeId: body.episode_id });
      return HttpResponse.json(
        makeJob({
          id: `enqueued-${enqueues.length}`,
          kind: body.kind,
          status: "queued",
          episode_id: body.episode_id,
        }),
      );
    }),
    http.post("/api/episodes/:id/export", ({ params }) => {
      exports.push(String(params.id));
      if (exportFails) {
        return HttpResponse.json({ code: "Conflict", detail: "export exploded" }, { status: 409 });
      }
      const job = makeJob({
        id: "export-job-1",
        kind: "export_labels",
        status: "queued",
        progress: 0,
        episode_id: String(params.id),
      });
      liveJobs.unshift(job);
      return HttpResponse.json(job);
    }),
    http.post("/api/episodes/:id/edit/build", ({ params }) => {
      builds.push(String(params.id));
      if (buildFails) {
        return HttpResponse.json(
          { code: "ServerError", detail: "build exploded" },
          { status: 500 },
        );
      }
      const job = makeJob({
        id: "build-job-1",
        kind: "filmcraft_build",
        status: "queued",
        progress: 0,
        episode_id: String(params.id),
      });
      liveJobs.unshift(job);
      return HttpResponse.json(job, { status: 202 });
    }),
    http.post("/api/episodes/:id/ingest", ({ params }) => {
      ingests.push(String(params.id));
      if (ingestFails) {
        return HttpResponse.json(
          { code: "ServerError", detail: "ingest exploded" },
          { status: 500 },
        );
      }
      return HttpResponse.json(
        makeEpisode({
          id: String(params.id),
          sources: [makeSource({ id: "src-new", kind: "mic", key: "new-mic" })],
        }),
      );
    }),
    http.patch("/api/episodes/:id/season", async ({ params, request }) => {
      const body = (await request.json()) as { season_id: string | null };
      moves.push({ episodeId: String(params.id), body });
      if (moveFails) {
        return HttpResponse.json(
          { code: "InvalidOperationError", detail: "move exploded" },
          { status: 422 },
        );
      }
      const season = seasons.find((row) => row.id === body.season_id);
      return HttpResponse.json({
        ...episode,
        season_id: body.season_id,
        season_name: season?.name ?? null,
      });
    }),
    http.patch("/api/episodes/:id/sources/:sourceId/kind", async ({ params, request }) => {
      const body = (await request.json()) as { kind: "mic" | "mixed" };
      const sourceId = String(params.sourceId);
      kinds.push({ sourceId, kind: body.kind });
      if (kindFails) {
        return HttpResponse.json({ code: "ServerError", detail: "kind exploded" }, { status: 500 });
      }
      const source = episode.sources.find((row) => row.id === sourceId);
      return HttpResponse.json({ ...(source ?? makeSource()), kind: body.kind });
    }),
    http.delete("/api/episodes/:id", ({ params }) => {
      deletes.push(String(params.id));
      if (deleteFails) {
        return HttpResponse.json(
          { code: "StorageError", detail: "object storage is unavailable" },
          { status: 500 },
        );
      }
      return new HttpResponse(null, { status: 204 });
    }),
  );

  return { episodeGets, exports, builds, ingests, enqueues, moves, kinds, deletes };
}

function LocationProbe() {
  const location = useLocation();
  return <span data-testid="location">{location.pathname}</span>;
}

function renderEpisodeHook(episodeId: string = EPISODE_ID): {
  result: { current: ReturnType<typeof useEpisodePage> };
  rerender: (episodeId: string) => void;
  client: QueryClient;
} {
  const client = createTestQueryClient();
  const wrapper = ({ children }: { children: ReactNode }) => (
    <TestQueryProvider client={client}>
      <MemoryRouter initialEntries={[`/episodes/${episodeId}`]}>
        {children}
        <LocationProbe />
      </MemoryRouter>
    </TestQueryProvider>
  );
  const { result, rerender } = renderHook(({ id }: { id: string }) => useEpisodePage(id), {
    initialProps: { id: episodeId },
    wrapper,
  });
  return {
    result,
    rerender: (id: string) => rerender({ id }),
    client,
  };
}

async function waitForEpisode(result: { current: ReturnType<typeof useEpisodePage> }) {
  await waitFor(() => expect(result.current.episode).not.toBeNull());
}

describe("useEpisodePage selection and media", () => {
  it("defaults to the angle source, keeps a valid selection, and falls back when it disappears", async () => {
    const episode = makeEpisode({
      sources: [
        makeSource({ id: "src-mic", kind: "mic", key: "host" }),
        makeSource({ id: ANGLE_ID, kind: "angle", key: "cam-a" }),
        makeSource({ id: ANGLE2_ID, kind: "angle", key: "cam-b" }),
      ],
    });
    const nextEpisode = makeEpisode({
      id: NEW_EPISODE_ID,
      sources: [makeSource({ id: "src-mic-2", kind: "mic", key: "host-2" })],
    });
    serveEpisodeApi({ episode, episodesById: { [NEW_EPISODE_ID]: nextEpisode } });
    const { result, rerender } = renderEpisodeHook();
    await waitForEpisode(result);

    expect(result.current.selectedId).toBe(ANGLE_ID);
    expect(result.current.selected?.id).toBe(ANGLE_ID);

    act(() => result.current.selectSource("src-mic"));
    expect(result.current.selectedId).toBe("src-mic");

    act(() => result.current.selectSource(ANGLE2_ID));
    expect(result.current.selectedId).toBe(ANGLE2_ID);

    rerender(NEW_EPISODE_ID);
    await waitFor(() => expect(result.current.episode?.id).toBe(NEW_EPISODE_ID));
    await waitFor(() => expect(result.current.selectedId).toBe("src-mic-2"));
  });

  it("initializes duration from the episode and only lets a positive finite media duration override it", async () => {
    serveEpisodeApi({ episode: makeEpisode({ duration_s: 600 }) });
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);
    await waitFor(() => expect(result.current.duration).toBe(600));

    act(() => result.current.onLoadedMetadata(Number.NaN));
    expect(result.current.duration).toBe(600);
    act(() => result.current.onLoadedMetadata(0));
    expect(result.current.duration).toBe(600);

    act(() => result.current.onLoadedMetadata(42));
    expect(result.current.duration).toBe(42);
    act(() => result.current.onLoadedMetadata(Number.POSITIVE_INFINITY));
    expect(result.current.duration).toBe(42);

    act(() => result.current.onTimeUpdate(12.5));
    expect(result.current.currentTime).toBe(12.5);
  });

  it("clamps seeks at zero and resets the position when the selected source changes", async () => {
    serveEpisodeApi({
      episode: makeEpisode({
        sources: [
          makeSource({ id: "src-mic", kind: "mic" }),
          makeSource({ id: ANGLE_ID, kind: "angle" }),
        ],
      }),
    });
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    act(() => result.current.seek(-5));
    expect(result.current.currentTime).toBe(0);
    act(() => result.current.seek(12));
    expect(result.current.currentTime).toBe(12);

    act(() => result.current.selectSource("src-mic"));
    expect(result.current.currentTime).toBe(0);
  });
});

describe("useEpisodePage derived flags", () => {
  it("marks exportRunning for queued/running exports of this episode or id-less rows only", async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: "exp-this",
          kind: "export_labels",
          status: "queued",
          episode_id: EPISODE_ID,
        }),
        makeJob({
          id: "exp-other",
          kind: "export_labels",
          status: "running",
          episode_id: "other-ep",
        }),
        makeJob({
          id: "exp-done",
          kind: "export_labels",
          status: "succeeded",
          episode_id: EPISODE_ID,
        }),
        makeJob({ id: "exp-null", kind: "export_labels", status: "running", episode_id: null }),
      ],
    });
    const { result, client } = renderEpisodeHook();
    await waitForEpisode(result);
    await waitFor(() => expect(result.current.jobs).toHaveLength(4));
    expect(result.current.exportRunning).toBe(true);

    await act(async () => {
      client.setQueryData(
        QUERY_KEYS.episodes.jobs(EPISODE_ID),
        jobsPage([
          makeJob({
            id: "exp-other",
            kind: "export_labels",
            status: "running",
            episode_id: "other-ep",
          }),
          makeJob({
            id: "exp-done",
            kind: "export_labels",
            status: "succeeded",
            episode_id: EPISODE_ID,
          }),
        ]),
      );
    });
    await waitFor(() => expect(result.current.exportRunning).toBe(false));
  });

  it("only allows re-ingest for pending/failed episodes and requires a succeeded analyze job", async () => {
    serveEpisodeApi({
      episode: makeEpisode({ status: "ready" }),
      jobs: [makeJob({ id: "an-1", kind: "analyze_episode", status: "succeeded" })],
    });
    const { result, client } = renderEpisodeHook();
    await waitForEpisode(result);
    await waitFor(() => expect(result.current.jobs).toHaveLength(1));

    expect(result.current.canReingest).toBe(false);
    expect(result.current.analyzeSucceeded).toBe(true);

    await act(async () => {
      client.setQueryData(
        QUERY_KEYS.episodes.detail(EPISODE_ID),
        makeEpisode({ status: "pending" }),
      );
    });
    await waitFor(() => expect(result.current.canReingest).toBe(true));
    await act(async () => {
      client.setQueryData(
        QUERY_KEYS.episodes.detail(EPISODE_ID),
        makeEpisode({ status: "failed" }),
      );
    });
    await waitFor(() => expect(result.current.canReingest).toBe(true));

    await act(async () => {
      client.setQueryData(
        QUERY_KEYS.episodes.jobs(EPISODE_ID),
        jobsPage([makeJob({ id: "an-2", kind: "analyze_episode", status: "failed" })]),
      );
    });
    await waitFor(() => expect(result.current.analyzeSucceeded).toBe(false));
  });

  it("records the first completed job set, then invalidates tracks/turns/stats once per new set", async () => {
    serveEpisodeApi({ jobs: [makeJob({ id: "job-a", status: "succeeded" })] });
    const { result, client } = renderEpisodeHook();
    await waitForEpisode(result);
    await waitFor(() => expect(result.current.jobs).toHaveLength(1));
    const invalidate = vi.spyOn(client, "invalidateQueries");

    expect(invalidate).not.toHaveBeenCalled();

    act(() =>
      client.setQueryData(
        QUERY_KEYS.episodes.jobs(EPISODE_ID),
        jobsPage([
          makeJob({ id: "job-a", status: "succeeded" }),
          makeJob({ id: "job-b", status: "succeeded" }),
        ]),
      ),
    );
    await waitFor(() => expect(invalidate).toHaveBeenCalledTimes(3));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: QUERY_KEYS.episodes.tracks(EPISODE_ID) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: QUERY_KEYS.episodes.turns(EPISODE_ID) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: QUERY_KEYS.episodes.stats(EPISODE_ID) });

    act(() =>
      client.setQueryData(
        QUERY_KEYS.episodes.jobs(EPISODE_ID),
        jobsPage([
          makeJob({ id: "job-a", status: "succeeded" }),
          makeJob({ id: "job-b", status: "succeeded" }),
        ]),
      ),
    );
    expect(invalidate).toHaveBeenCalledTimes(3);
  });
});

describe("useEpisodePage actions", () => {
  it("exports labels, refreshes jobs, and surfaces a failure without staying exporting", async () => {
    const state = serveEpisodeApi();
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    await act(async () => {
      await result.current.exportLabels();
    });
    expect(state.exports).toEqual([EPISODE_ID]);
    expect(result.current.exporting).toBe(false);
    expect(result.current.exportError).toBeNull();
    await waitFor(() =>
      expect(result.current.jobs.some((job) => job.kind === "export_labels")).toBe(true),
    );

    serveEpisodeApi({ exportFails: true });
    await act(async () => {
      await result.current.exportLabels();
    });
    expect(result.current.exportError).toBe("export exploded");
    expect(result.current.exporting).toBe(false);
  });

  it("builds the edit project, notes success, and surfaces a failure", async () => {
    const state = serveEpisodeApi();
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    await act(async () => {
      await result.current.buildProject();
    });
    expect(state.builds).toEqual([EPISODE_ID]);
    expect(result.current.buildNote).toBe("Edit project build queued.");
    expect(result.current.buildingProject).toBe(false);

    serveEpisodeApi({ buildFails: true });
    await act(async () => {
      await result.current.buildProject();
    });
    expect(result.current.buildError).toBe("build exploded");
    expect(result.current.buildingProject).toBe(false);
  });

  it("re-ingests: updates the cache, selects the first source, closes, and enqueues analysis", async () => {
    const state = serveEpisodeApi();
    const { result, client } = renderEpisodeHook();
    await waitForEpisode(result);

    await act(async () => {
      await result.current.reingest();
    });

    const cached = client.getQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(EPISODE_ID));
    expect(cached?.sources[0]?.id).toBe("src-new");
    expect(result.current.selectedId).toBe("src-new");
    expect(result.current.reingestOpen).toBe(false);
    expect(result.current.saving).toBe(false);
    expect(state.enqueues).toEqual([{ kind: "analyze_episode", episodeId: EPISODE_ID }]);
  });

  it("keeps the re-ingest dialog open with the error when ingest fails", async () => {
    serveEpisodeApi({ ingestFails: true });
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    act(() => result.current.setReingestOpen(true));
    await act(async () => {
      await result.current.reingest();
    });
    expect(result.current.reingestOpen).toBe(true);
    expect(result.current.formError).toBe("ingest exploded");
    expect(result.current.saving).toBe(false);
  });

  it("moves the season into the cache, skips no-op moves, and keeps the old season on failure", async () => {
    const state = serveEpisodeApi({ seasons: [makeSeason({ name: "Season 7" })] });
    const { result, client } = renderEpisodeHook();
    await waitForEpisode(result);

    await act(async () => {
      await result.current.moveSeason("");
    });
    expect(state.moves).toHaveLength(0);

    await act(async () => {
      await result.current.moveSeason(SEASON_ID);
    });
    expect(state.moves).toHaveLength(1);
    expect(
      client.getQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(EPISODE_ID))?.season_id,
    ).toBe(SEASON_ID);
    expect(result.current.movingSeason).toBe(false);

    serveEpisodeApi({ moveFails: true });
    await act(async () => {
      await result.current.moveSeason("another-season");
    });
    expect(result.current.seasonError).toBe("move exploded");
    expect(result.current.movingSeason).toBe(false);
    expect(
      client.getQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(EPISODE_ID))?.season_id,
    ).toBe(SEASON_ID);
  });

  it("reclassifies a source by reloading the episode, and clears busy state after a failure", async () => {
    const state = serveEpisodeApi();
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);
    const getsBefore = state.episodeGets.length;

    await act(async () => {
      await result.current.reclassifySource(makeSource(), "mixed");
    });
    expect(state.kinds).toEqual([{ sourceId: "source-mic", kind: "mixed" }]);
    expect(state.episodeGets.length).toBe(getsBefore + 1);
    expect(result.current.sourceKindBusyId).toBeNull();

    serveEpisodeApi({ kindFails: true });
    await act(async () => {
      await result.current.reclassifySource(makeSource(), "mic");
    });
    expect(result.current.sourceKindError).toBe("kind exploded");
    expect(result.current.sourceKindBusyId).toBeNull();
  });

  it("deletes and navigates to the show, or keeps the page with the error", async () => {
    const state = serveEpisodeApi();
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    act(() => result.current.openDelete());
    expect(result.current.deleteOpen).toBe(true);
    await act(async () => {
      await result.current.confirmDelete();
    });
    expect(state.deletes).toEqual([EPISODE_ID]);
    expect(result.current.deleteOpen).toBe(false);
    await waitFor(() =>
      expect(screen.getByTestId("location")).toHaveTextContent(`/shows/${SHOW_ID}`),
    );
  });

  it("keeps the page open with the error when deletion fails", async () => {
    const state = serveEpisodeApi({ deleteFails: true });
    const { result } = renderEpisodeHook();
    await waitForEpisode(result);

    act(() => result.current.openDelete());
    await act(async () => {
      await result.current.confirmDelete();
    });
    expect(state.deletes).toEqual([EPISODE_ID]);
    expect(result.current.deleteError).toBe("object storage is unavailable");
    expect(result.current.deleting).toBe(false);
    expect(result.current.deleteOpen).toBe(true);
    expect(screen.getByTestId("location")).toHaveTextContent(`/episodes/${EPISODE_ID}`);
  });
});

describe("useEpisodePage query state", () => {
  it("maps loading to a null episode/selection, exposes the error, and refetches on load()", async () => {
    serveEpisodeApi({ episodeFails: true });
    const { result } = renderEpisodeHook();

    expect(result.current.loading).toBe(true);
    expect(result.current.episode).toBeNull();
    expect(result.current.selected).toBeNull();

    await waitFor(() => expect(result.current.error).toBeTruthy());
    expect(result.current.loading).toBe(false);
    expect(result.current.episode).toBeNull();

    server.use(http.get("/api/episodes/:id", () => HttpResponse.json(makeEpisode())));
    await act(async () => {
      await result.current.load();
    });
    await waitFor(() => expect(result.current.error).toBeNull());
    expect(result.current.episode?.id).toBe(EPISODE_ID);
  });
});
