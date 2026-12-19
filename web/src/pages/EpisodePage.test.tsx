import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { EpisodeDetail, FaceTrack, Job, Season, SpeakerTurn } from "../api/types";
import { resolveWidgetSlots } from "../core/registry";
import {
  EPISODE_ID,
  makeEpisode,
  makeEpisodeStats,
  makeJob,
  makePersonStats,
  makeSeason,
  makeSource,
  makeTrack,
  makeTurn,
  NEW_EPISODE_ID,
  SEASON_ID,
  SEASON2_ID,
  SHOW_ID,
} from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { EPISODE_WORKSPACE_SLOTS, EpisodePage, type EpisodeWorkspaceContext } from "./EpisodePage";

interface MoveCall {
  episodeId: string;
  body: unknown;
}

interface ExportCall {
  episodeId: string;
  body: unknown;
}

interface KindCall {
  sourceId: string;
  kind: string;
}

function serveEpisodeApi({
  jobs = [],
  exportFails = false,
  deleteFails = false,
  turns = [],
  tracks = [],
  stats = makeEpisodeStats({ persons: [] }),
  episode = makeEpisode(),
  seasons = [],
  moveFails = false,
}: {
  jobs?: Job[];
  exportFails?: boolean;
  deleteFails?: boolean;
  turns?: SpeakerTurn[];
  tracks?: FaceTrack[];
  stats?: ReturnType<typeof makeEpisodeStats>;
  episode?: EpisodeDetail;
  seasons?: Season[];
  moveFails?: boolean;
} = {}) {
  const liveJobs = [...jobs];
  const exports: ExportCall[] = [];
  const deletes: string[] = [];
  const moves: MoveCall[] = [];
  const builds: string[] = [];
  const kinds: KindCall[] = [];

  server.use(
    http.get("/api/episodes/:id", () => HttpResponse.json(episode)),
    http.get("/api/shows/:showId/seasons", () => HttpResponse.json(seasons)),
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
      const source = episode.sources.find((row) => row.id === sourceId);
      if (!source) {
        return HttpResponse.json(
          { code: "NotFoundError", detail: "source missing" },
          { status: 404 },
        );
      }
      source.kind = body.kind;
      return HttpResponse.json(source);
    }),
    http.get("/api/episodes/:id/tracks", () =>
      HttpResponse.json({ items: tracks, total: tracks.length, limit: 500, offset: 0 }),
    ),
    http.get("/api/episodes/:id/stats", () => HttpResponse.json(stats)),
    http.get("/api/episodes/:id/turns", ({ request }) => {
      const params = new URL(request.url).searchParams;
      const limit = Number(params.get("limit") ?? 500);
      const offset = Number(params.get("offset") ?? 0);
      return HttpResponse.json({
        items: turns.slice(offset, offset + limit),
        total: turns.length,
        limit,
        offset,
      });
    }),
    http.get("/api/jobs", () =>
      HttpResponse.json({
        items: liveJobs,
        total: liveJobs.length,
        limit: 100,
        offset: 0,
      }),
    ),
    http.post("/api/episodes/:id/export", async ({ params, request }) => {
      exports.push({
        episodeId: String(params.id),
        body: await request.json(),
      });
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

  return { exports, deletes, moves, builds, kinds };
}

function renderEpisodePage() {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id" element={<EpisodePage />} />
          <Route path="/shows/:id" element={<div>Show overview</div>} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

async function waitForEpisode() {
  await screen.findByRole("heading", { name: "Pilot" });
}

/** A real navigation so the page sees a new `:id` without remounting. */
function EpisodeNavButton({ to }: { to: string }) {
  const navigate = useNavigate();
  return (
    <button type="button" onClick={() => navigate(to)}>
      Go to other episode
    </button>
  );
}

function renderEpisodePageWithNav(nextEpisodeId: string) {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}`]}>
      <ReactRouterUiProvider>
        <EpisodeNavButton to={`/episodes/${nextEpisodeId}`} />
        <Routes>
          <Route path="/episodes/:id" element={<EpisodePage />} />
          <Route path="/shows/:id" element={<div>Show overview</div>} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

interface DeferredEpisode {
  promise: Promise<EpisodeDetail>;
  resolve: (episode: EpisodeDetail) => void;
}

/** A manually-resolved episode-detail response, keyed by episode id. */
function deferredEpisode(): DeferredEpisode {
  let resolve: (episode: EpisodeDetail) => void = () => {};
  const promise = new Promise<EpisodeDetail>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

/** Drain the MSW/fetch promise chain so a settled load has fully continued. */
async function flushLoads(): Promise<void> {
  await act(async () => {
    for (let i = 0; i < 50; i += 1) await Promise.resolve();
    await new Promise((resolve) => setTimeout(resolve, 0));
    for (let i = 0; i < 50; i += 1) await Promise.resolve();
  });
}

describe("EpisodePage workspace slots", () => {
  it("renders workspace panels in declared slot order with a11y contracts", async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: "job-faces",
          kind: "detect_faces",
          status: "running",
          progress: 0.5,
          episode_id: EPISODE_ID,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    const slots = resolveWidgetSlots(EPISODE_WORKSPACE_SLOTS, {} as EpisodeWorkspaceContext);
    expect(slots.map((slot) => slot.id)).toEqual([
      "pipeline",
      "analysis",
      "timeline",
      "stats",
      "transcript",
      "faces",
    ]);
    expect(slots.map((slot) => slot.label)).toEqual([
      "Pipeline",
      "Analysis",
      "Timeline",
      "Statistics",
      "Transcript",
      "Face gallery",
    ]);
    for (const slot of slots) {
      expect(slot.a11y.headingLevel).toBe(2);
      expect(slot.a11y.keyboard).toEqual([]);
      expect(slot.a11y.motion).toBe("respects-reduced-motion");
      expect(["polite", "assertive", "none"]).toContain(slot.a11y.liveRegion);
    }
    expect(slots.find((slot) => slot.id === "analysis")?.a11y.liveRegion).toBe("assertive");
    expect(slots.find((slot) => slot.id === "transcript")?.a11y.liveRegion).toBe("assertive");
    expect(slots.find((slot) => slot.id === "timeline")?.a11y.liveRegion).toBe("none");

    const headings = slots.map((slot) =>
      screen.getByRole("heading", { level: 2, name: slot.label }),
    );
    for (let index = 1; index < headings.length; index += 1) {
      expect(
        headings[index - 1]?.compareDocumentPosition(headings[index] as Node) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
    }
  });

  it("feeds one EpisodePage seek into Timeline and FaceGallery", async () => {
    const user = userEvent.setup();
    const track = makeTrack({
      id: "track-1",
      source_id: "source-mic",
      cluster: "mic:c1",
      start_s: 30,
      end_s: 40,
    });
    serveEpisodeApi({
      tracks: [track],
      turns: [
        makeTurn({
          id: "turn-1",
          cluster: "SPEAKER_00",
          start_s: 10,
          end_s: 20,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    const progress = await screen.findByRole("progressbar", { name: "Playback position" });
    expect(progress).toHaveAttribute("aria-valuenow", "0");

    const faceTile = screen
      .getAllByRole("button", { name: /Face 1/ })
      .find((button) => !button.hasAttribute("aria-label"));
    expect(faceTile).toBeDefined();
    await user.click(faceTile as HTMLElement);
    expect(progress).toHaveAttribute("aria-valuenow", "35");

    await user.click(
      screen.getByRole("button", { name: "Speaker turn (Unknown speaker) from 0:10 to 0:20" }),
    );
    expect(progress).toHaveAttribute("aria-valuenow", "15");
  });

  it("finds no serious or critical axe violations on the episode workspace", async () => {
    serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();
    await screen.findByRole("heading", { level: 2, name: "Statistics" });
    await expectNoSeriousAxeViolations(document.body);
  });
});

describe("EpisodePage header actions", () => {
  it("links to the in-app editor route in the same tab beside Identity review", async () => {
    serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    const editor = screen.getByRole("link", { name: /open in editor/i });
    expect(editor).toHaveAttribute("href", `/episodes/${EPISODE_ID}/editor`);
    expect(editor).not.toHaveAttribute("target");
    expect(editor).not.toHaveAttribute("rel");
    expect(screen.getByRole("link", { name: /identity review/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /export labels/i })).toBeEnabled();
  });

  it("shows a pipeline strip derived from recorded jobs only", async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({ kind: "transcribe", status: "succeeded", episode_id: EPISODE_ID }),
        makeJob({
          id: "job-faces",
          kind: "detect_faces",
          status: "running",
          progress: 0.5,
          episode_id: EPISODE_ID,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    const strip = await screen.findByRole("list", { name: "Pipeline stages" });
    expect(within(strip).getByText("Transcribe episode")).toBeInTheDocument();
    expect(within(strip).getByText("Detect faces")).toBeInTheDocument();
    expect(within(strip).getByText("Done")).toBeInTheDocument();
    expect(within(strip).getByText("Running")).toBeInTheDocument();
    expect(within(strip).queryByText("Analyze episode")).not.toBeInTheDocument();
  });

  it("queues an edit project build from the header actions", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole("button", { name: /build edit project/i }));

    await waitFor(() => expect(state.builds).toEqual([EPISODE_ID]));
    expect(await screen.findByText("Edit project build queued.")).toBeVisible();
  });

  it("exports labels for the episode and disables while the queued job is listed", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole("button", { name: /export labels/i }));

    await waitFor(() => expect(state.exports).toHaveLength(1));
    expect(state.exports).toEqual([{ episodeId: EPISODE_ID, body: {} }]);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /export labels/i })).toBeDisabled(),
    );
  });

  it("disables Export labels while an export_labels job is running", async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: "export-job-running",
          kind: "export_labels",
          status: "running",
          progress: 0.5,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /export labels/i })).toBeDisabled(),
    );
  });

  it("keeps Export labels enabled after a finished export job", async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: "export-job-done",
          kind: "export_labels",
          status: "succeeded",
          progress: 1,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    expect(screen.getByRole("button", { name: /export labels/i })).toBeEnabled();
  });

  it("scans every turns page for the ASD output signal", async () => {
    const turns = Array.from({ length: 501 }, (_, index) =>
      makeTurn({
        id: `turn-${index}`,
        start_s: index * 2,
        end_s: index * 2 + 1,
        asd_score: index === 500 ? 0.9 : null,
      }),
    );
    serveEpisodeApi({ turns });
    renderEpisodePage();
    await waitForEpisode();

    // Diarize (turns exist) and Active speaker (asd_score only on the second
    // page) both resolve to the outputs-based done state; a first-page-only
    // load would leave Active speaker at No results yet.
    expect(await screen.findAllByText("Done — no separate run recorded")).toHaveLength(2);
  });

  it("shows the export failure inline", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({ exportFails: true });
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole("button", { name: /export labels/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("export exploded");
    expect(state.exports).toEqual([{ episodeId: EPISODE_ID, body: {} }]);
    expect(screen.getByRole("button", { name: /export labels/i })).toBeEnabled();
  });

  it("confirms deletion with truthful copy, deletes, and navigates to the show", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole("button", { name: /delete episode/i }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Delete Pilot?")).toBeInTheDocument();
    expect(
      within(dialog).getByText(/master files and analysis are removed from storage/i),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText(
        /face tracks, speaker turns, identity matches, match history, labels and edit project are deleted/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText(
        /Voiceprints and faceprints enrolled from this episode stay on the show/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText(/job history is kept without the link to this episode/i),
    ).toBeInTheDocument();
    expect(state.deletes).toEqual([]);

    await user.click(within(dialog).getByRole("button", { name: "Delete episode" }));

    expect(await screen.findByText("Show overview")).toBeInTheDocument();
    expect(state.deletes).toEqual([EPISODE_ID]);
    expect(screen.queryByRole("heading", { name: "Pilot" })).not.toBeInTheDocument();
  });

  it("shows a delete failure in the dialog and stays on the episode", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({ deleteFails: true });
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole("button", { name: /delete episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Delete episode" }));

    expect(await within(dialog).findByText("object storage is unavailable")).toBeInTheDocument();
    expect(state.deletes).toEqual([EPISODE_ID]);
    // Radix aria-hides the page behind the open dialog.
    expect(screen.getByRole("heading", { name: "Pilot", hidden: true })).toBeInTheDocument();
    expect(within(dialog).getByRole("button", { name: "Delete episode" })).toBeEnabled();
  });
});

describe("EpisodePage stale responses", () => {
  it("ignores episode A resolving after navigation to B, and keeps B loading", async () => {
    const user = userEvent.setup();
    serveEpisodeApi();
    const pending = new Map<string, DeferredEpisode>();
    server.use(
      http.get("/api/episodes/:id", async ({ params }) => {
        const deferred = deferredEpisode();
        pending.set(String(params.id), deferred);
        return HttpResponse.json(await deferred.promise);
      }),
    );
    renderEpisodePageWithNav(NEW_EPISODE_ID);

    await waitFor(() => expect(pending.has(EPISODE_ID)).toBe(true));
    await user.click(screen.getByRole("button", { name: "Go to other episode" }));
    await waitFor(() => expect(pending.has(NEW_EPISODE_ID)).toBe(true));

    // Slow A resolves after the user is already on B: its data must not
    // overwrite B, and its `finally` must not clear B's loading state.
    await act(async () => {
      pending.get(EPISODE_ID)?.resolve(makeEpisode());
    });
    await flushLoads();
    expect(screen.getByText("Loading episode…")).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Pilot" })).not.toBeInTheDocument();

    await act(async () => {
      pending
        .get(NEW_EPISODE_ID)
        ?.resolve(makeEpisode({ id: NEW_EPISODE_ID, title: "Second episode" }));
    });
    expect(await screen.findByRole("heading", { name: "Second episode" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Pilot" })).not.toBeInTheDocument();
    expect(screen.queryByText("Loading episode…")).not.toBeInTheDocument();
  });
});

describe("EpisodePage season breadcrumb and assignment", () => {
  it("shows real show and season names in the breadcrumb, both linking to the show", async () => {
    serveEpisodeApi({
      episode: makeEpisode({ season_id: SEASON_ID, season_name: "Season 7" }),
      seasons: [makeSeason({ name: "Season 7" })],
    });
    renderEpisodePage();
    await waitForEpisode();

    const shows = screen.getByRole("link", { name: "Shows" });
    const show = screen.getByRole("link", { name: "Late Night" });
    const season = screen.getByRole("link", { name: "Season 7" });
    expect(shows).toHaveAttribute("href", "/shows");
    expect(show).toHaveAttribute("href", `/shows/${SHOW_ID}`);
    expect(season).toHaveAttribute("href", `/shows/${SHOW_ID}`);
    const links = screen.getAllByRole("link");
    expect(links.indexOf(show)).toBeLessThan(links.indexOf(season));
  });

  it("shows Needs season in the breadcrumb for an unseasoned episode", async () => {
    serveEpisodeApi({ seasons: [makeSeason({ name: "Season 7" })] });
    renderEpisodePage();
    await waitForEpisode();

    expect(screen.getByRole("link", { name: "Late Night" })).toHaveAttribute(
      "href",
      `/shows/${SHOW_ID}`,
    );
    expect(screen.getByRole("link", { name: "Needs season" })).toHaveAttribute(
      "href",
      `/shows/${SHOW_ID}`,
    );
  });

  it("moves the episode to a season and back to No season via the select", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({
      seasons: [makeSeason({ name: "Season 7" }), makeSeason({ id: SEASON2_ID, name: "Season 8" })],
    });
    renderEpisodePage();
    await waitForEpisode();

    const select = await screen.findByLabelText("Season");
    expect(select).toHaveValue("");
    await user.selectOptions(select, SEASON_ID);

    await waitFor(() => expect(state.moves).toHaveLength(1));
    expect(state.moves).toEqual([{ episodeId: EPISODE_ID, body: { season_id: SEASON_ID } }]);
    expect(await screen.findByRole("link", { name: "Season 7" })).toBeInTheDocument();
    expect(select).toHaveValue(SEASON_ID);

    await user.selectOptions(select, "");
    await waitFor(() => expect(state.moves).toHaveLength(2));
    expect(state.moves[1]).toEqual({
      episodeId: EPISODE_ID,
      body: { season_id: null },
    });
    expect(await screen.findByRole("link", { name: "Needs season" })).toBeInTheDocument();
    expect(select).toHaveValue("");
  });

  it("shows a move failure inline and keeps the current season", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({
      seasons: [makeSeason({ name: "Season 7" })],
      moveFails: true,
    });
    renderEpisodePage();
    await waitForEpisode();

    const select = await screen.findByLabelText("Season");
    await user.selectOptions(select, SEASON_ID);

    expect(await screen.findByRole("alert")).toHaveTextContent("move exploded");
    expect(state.moves).toEqual([{ episodeId: EPISODE_ID, body: { season_id: SEASON_ID } }]);
    expect(select).toHaveValue("");
  });
});

describe("EpisodePage source roles", () => {
  it("reclassifies a microphone as the program mix from the Sources panel", async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({
      episode: makeEpisode({
        sources: [
          makeSource({ id: "src-cam", kind: "angle", key: "cam", width: 1920, height: 1080 }),
          makeSource({ id: "src-mic", kind: "mic", key: "host" }),
          makeSource({
            id: "src-synth",
            kind: "mixed",
            key: "program-mix",
            path: "shows/x/analysis/audio/program-mix.wav",
          }),
        ],
      }),
    });
    renderEpisodePage();
    await waitForEpisode();

    const select = await screen.findByLabelText("Audio role for host");
    expect(screen.queryByLabelText("Audio role for cam")).toBeNull();
    expect(screen.queryByLabelText("Audio role for program-mix")).toBeNull();

    await user.selectOptions(select, "mixed");

    await waitFor(() => expect(state.kinds).toEqual([{ sourceId: "src-mic", kind: "mixed" }]));
    await waitFor(() => expect(select).toHaveValue("mixed"));
  });
});

describe("EpisodePage statistics", () => {
  it("renders the statistics panel with a person row and coverage line", async () => {
    serveEpisodeApi({
      stats: makeEpisodeStats({
        persons: [makePersonStats({ person_name: "Ada", speaking_s: 300 })],
      }),
    });
    renderEpisodePage();
    await waitForEpisode();

    expect(await screen.findByText("Statistics")).toBeInTheDocument();
    expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0);
    expect(screen.getByText(/Coverage: 100\.0% of segments attributed/)).toBeInTheDocument();
  });
});
