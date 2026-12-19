import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveWidgetSlots } from "../core/registry";
import {
  EPISODE_ID,
  makeEpisode,
  makePersonStats,
  makeRollupStats,
  makeSeason,
  NEW_EPISODE_ID,
  SEASON_ID,
  SEASON2_ID,
  SHOW_ID,
} from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { serveShowResourcesApi } from "../test/resources-api";
import { server, useFetchFormDataSerializer } from "../test/server";
import { SHOW_TAB_SLOTS, ShowPage } from "./ShowPage";

/** jsdom FormData is not serializable by Node fetch; see test/server. */
function useFetchCompatibleFormData() {
  useFetchFormDataSerializer();
}

afterEach(() => {
  vi.unstubAllGlobals();
});

/** Mock the dialog's best-effort operator fetch. */
function serveUploadCap({ operatorFails = false }: { operatorFails?: boolean } = {}) {
  const state = { operatorRequested: false };
  server.use(
    http.get("/api/settings/operator", () => {
      state.operatorRequested = true;
      if (operatorFails) {
        return HttpResponse.json(
          { code: "HTTPError", detail: "operator unavailable" },
          { status: 503 },
        );
      }
      return HttpResponse.json({
        upload_max_bytes: 16 * 1024 ** 3,
        upload_max_files: 42,
      });
    }),
  );
  return state;
}

function renderShowPage() {
  return render(
    <MemoryRouter initialEntries={[`/shows/${SHOW_ID}`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/shows/:id" element={<ShowPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe("ShowPage tabs", () => {
  it("renders tabs in declared slot order with a11y contracts", async () => {
    serveShowResourcesApi();
    renderShowPage();
    await screen.findByText("Pilot");

    const slots = resolveWidgetSlots(SHOW_TAB_SLOTS, {
      showId: SHOW_ID,
      seasons: [],
      episodesPanel: null,
    });
    expect(slots.map((slot) => slot.id)).toEqual(["episodes", "resources", "stats"]);
    expect(slots.map((slot) => slot.label)).toEqual(["Episodes", "Resources", "Stats"]);
    expect(slots.map((slot) => slot.keepMounted)).toEqual([true, false, false]);
    for (const slot of slots) {
      expect(slot.a11y.headingLevel).toBe(2);
      expect(slot.a11y.keyboard).toContain("tabs");
      expect(slot.a11y.motion).toBe("none");
      expect(slot.a11y.liveRegion).toBe("none");
    }
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual([
      "Episodes",
      "Resources",
      "Stats",
    ]);
  });

  it("finds no serious or critical axe violations in the tab slots", async () => {
    serveShowResourcesApi();
    renderShowPage();
    await screen.findByText("Pilot");
    await expectNoSeriousAxeViolations(screen.getByRole("tablist", { name: "Sections" }));
    await expectNoSeriousAxeViolations(screen.getByRole("tabpanel", { name: "Episodes" }));
  });

  it("switches to Resources and back without losing the episodes content", async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    renderShowPage();

    expect(await screen.findByText("Pilot")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Resources" }));
    expect(await screen.findByText("No resources yet")).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Episodes" }));
    expect(screen.getByText("Pilot")).toBeVisible();
  });

  it("switches to Stats and renders show and season rollups", async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    server.use(
      http.get("/api/shows/:showId/seasons", () => HttpResponse.json([makeSeason()])),
      http.get("/api/shows/:showId/stats", () =>
        HttpResponse.json(
          makeRollupStats({
            episode_count: 2,
            persons: [
              makePersonStats({
                person_name: "Ada",
                appearances_speaking: 2,
                appearances_visible: 1,
              }),
            ],
          }),
        ),
      ),
      http.get("/api/shows/:showId/seasons/:seasonId/stats", () =>
        HttpResponse.json(
          makeRollupStats({
            scope: "season",
            season_id: SEASON_ID,
            persons: [makePersonStats({ person_name: "Ada", appearances_speaking: 2 })],
          }),
        ),
      ),
    );
    renderShowPage();

    expect(await screen.findByText("Pilot")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Stats" }));

    expect(await screen.findByText("Show statistics")).toBeInTheDocument();
    expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0);
    expect((await screen.findAllByText(/2 speaking · 1 visible/)).length).toBeGreaterThan(0);
    expect(await screen.findByText("Season 1 statistics")).toBeInTheDocument();
  });

  // Resources-by-kind/archived filtering and the empty-catalog state are
  // owned by ResourcesPanel.test.tsx; the tab-switch test above keeps only
  // the ShowPage-level wiring.

  // ShowPage renders its own inline editor Link (no shared component with
  // EpisodePage), so its same-tab semantics need this smoke here.
  it("links each episode row to the in-app editor route in the same tab", async () => {
    serveShowResourcesApi();
    renderShowPage();
    await screen.findByText("Pilot");

    const link = screen.getByRole("link", { name: /open in editor/i });
    expect(link).toHaveAttribute("href", `/episodes/${EPISODE_ID}/editor`);
    expect(link).not.toHaveAttribute("target");
    expect(link).not.toHaveAttribute("rel");
  });

  it("shows the upload cap hint in the new-episode dialog", async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    serveUploadCap();
    renderShowPage();
    await screen.findByText("Pilot");

    await user.click(screen.getByRole("button", { name: /new episode/i }));

    expect(await screen.findByText(/16\.0 GiB/)).toBeVisible();
    expect(screen.getByText(/42 files\./)).toBeVisible();
    // The folder-layout hint stays beside the cap hint.
    expect(screen.getByText("angles/")).toBeVisible();
    expect(screen.getByText("audio/")).toBeVisible();
  });

  it("hides the upload cap hint when operator settings fail to load", async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    const state = serveUploadCap({ operatorFails: true });
    renderShowPage();
    await screen.findByText("Pilot");

    await user.click(screen.getByRole("button", { name: /new episode/i }));

    await waitFor(() => expect(state.operatorRequested).toBe(true));
    expect(screen.getByRole("button", { name: /choose files/i })).toBeVisible();
    expect(screen.queryByText(/GiB/)).not.toBeInTheDocument();
  });
});

describe("ShowPage seasons", () => {
  const season7 = makeSeason({ name: "Season 7", episode_count: 2 });
  const season8 = makeSeason({ id: SEASON2_ID, name: "Season 8", episode_count: 1 });
  const alpha = () =>
    makeEpisode({
      id: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
      title: "Alpha",
      season_id: SEASON_ID,
      season_name: "Season 7",
    });
  const beta = () =>
    makeEpisode({
      id: "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
      title: "Beta",
      season_id: SEASON_ID,
      season_name: "Season 7",
    });
  const gamma = () =>
    makeEpisode({
      id: "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
      title: "Gamma",
      season_id: SEASON2_ID,
      season_name: "Season 8",
    });
  const delta = () =>
    makeEpisode({
      id: "dddddddd-dddd-4ddd-8ddd-dddddddddddd",
      title: "Delta",
      season_id: null,
      season_name: null,
    });

  it("groups episodes under season headings with counts and a Needs season group", async () => {
    serveShowResourcesApi({
      seasons: [season7, season8],
      episodes: [alpha(), gamma(), beta(), delta()],
    });
    renderShowPage();
    await screen.findByText("Alpha");

    expect(screen.getByRole("heading", { name: /Season 7 \(2 episodes\)/ })).toBeVisible();
    expect(screen.getByRole("heading", { name: /Season 8 \(1 episode\)/ })).toBeVisible();
    const season7Region = screen.getByRole("region", { name: "Season 7" });
    const alphaText = within(season7Region).getByText("Alpha");
    const betaText = within(season7Region).getByText("Beta");
    expect(
      alphaText.compareDocumentPosition(betaText) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    const season8Region = screen.getByRole("region", { name: "Season 8" });
    expect(within(season8Region).getByText("Gamma")).toBeVisible();
    const needsRegion = screen.getByRole("region", { name: "Needs season" });
    expect(within(needsRegion).getByText("Delta")).toBeVisible();
    expect(screen.getByRole("heading", { name: /Needs season \(1 episode\)/ })).toBeVisible();
  });

  it("filters episodes by title client-side and restores them on clear", async () => {
    const user = userEvent.setup();
    serveShowResourcesApi({
      seasons: [season7, season8],
      episodes: [alpha(), gamma(), beta(), delta()],
    });
    renderShowPage();
    await screen.findByText("Alpha");

    const search = screen.getByLabelText("Search episodes");
    await user.type(search, "alp");
    expect(screen.getByText("Alpha")).toBeVisible();
    expect(screen.queryByText("Beta")).not.toBeInTheDocument();
    expect(screen.queryByText("Gamma")).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Season 8" })).not.toBeInTheDocument();

    await user.clear(search);
    expect(screen.getByText("Beta")).toBeVisible();

    await user.type(search, "zzz");
    expect(await screen.findByText(/No episodes match/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear search" }));
    expect(screen.getByText("Beta")).toBeVisible();
  });

  it("hides the Needs season group when every episode is seasoned", async () => {
    serveShowResourcesApi({ seasons: [season7, season8], episodes: [alpha(), gamma()] });
    renderShowPage();
    await screen.findByText("Alpha");

    expect(screen.queryByRole("region", { name: "Needs season" })).not.toBeInTheDocument();
    expect(screen.queryByText(/Needs season/)).not.toBeInTheDocument();
  });

  it("shows only the Needs season group plus New season when there are no seasons", async () => {
    serveShowResourcesApi({ seasons: [], episodes: [delta()] });
    renderShowPage();
    await screen.findByText("Delta");

    const needsRegion = screen.getByRole("region", { name: "Needs season" });
    expect(within(needsRegion).getByText("Delta")).toBeVisible();
    expect(screen.getByRole("button", { name: /new season/i })).toBeVisible();
  });

  it("creates a season from the dialog and surfaces a duplicate-name error", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    renderShowPage();
    await screen.findByText("Alpha");

    await user.click(screen.getByRole("button", { name: /new season/i }));
    let dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Season name"), "Season 9");
    await user.click(within(dialog).getByRole("button", { name: /create season/i }));
    expect(await screen.findByRole("heading", { name: /Season 9 \(0 episodes\)/ })).toBeVisible();
    expect(state.seasonCreations).toEqual(["Season 9"]);

    await user.click(screen.getByRole("button", { name: /new season/i }));
    dialog = await screen.findByRole("dialog");
    await user.type(within(dialog).getByLabelText("Season name"), "season 7");
    await user.click(within(dialog).getByRole("button", { name: /create season/i }));
    expect(await within(dialog).findByRole("alert")).toBeVisible();
    expect(state.seasons.map((season) => season.name)).toEqual(["Season 7", "Season 9"]);
  });

  it("renames a season from a pre-filled dialog", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    renderShowPage();
    await screen.findByText("Alpha");

    const region = screen.getByRole("region", { name: "Season 7" });
    await user.click(within(region).getByRole("button", { name: /rename/i }));
    const dialog = await screen.findByRole("dialog");
    const input = within(dialog).getByLabelText("Season name");
    expect(input).toHaveValue("Season 7");
    await user.clear(input);
    await user.type(input, "Season Seven");
    await user.click(within(dialog).getByRole("button", { name: /rename season/i }));

    expect(await screen.findByRole("heading", { name: /Season Seven/ })).toBeVisible();
    expect(state.seasonRenames).toEqual([{ seasonId: SEASON_ID, name: "Season Seven" }]);
  });

  it("deletes a season with confirm copy stating episodes become unseasoned and are not deleted", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    renderShowPage();
    await screen.findByText("Alpha");

    const region = screen.getByRole("region", { name: "Season 7" });
    await user.click(within(region).getByRole("button", { name: /delete/i }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/become unseasoned/)).toBeInTheDocument();
    expect(within(dialog).getByText(/not deleted/)).toBeInTheDocument();
    expect(state.seasonDeletes).toEqual([]);

    await user.click(within(dialog).getByRole("button", { name: "Delete season" }));

    const needsRegion = await screen.findByRole("region", { name: "Needs season" });
    expect(within(needsRegion).getByText("Alpha")).toBeVisible();
    expect(screen.queryByRole("region", { name: "Season 7" })).not.toBeInTheDocument();
    expect(state.seasonDeletes).toEqual([SEASON_ID]);
  });

  it("blocks a selection above the upload file cap before any request", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    serveUploadCap();
    const { container } = renderShowPage();
    await screen.findByText("Alpha");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), SEASON_ID);

    const tooMany = Array.from(
      { length: 43 },
      (_, index) => new File(["x"], `angle-${index}.mp4`, { type: "video/mp4" }),
    );
    const fileInput = container.querySelector('input[type="file"]');
    expect(fileInput).not.toBeNull();
    fireEvent.change(fileInput as HTMLInputElement, { target: { files: tooMany } });

    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      /one upload accepts at most 42/,
    );
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));
    expect(state.uploads).toEqual([]);
    expect(state.requestOrder).not.toContain("uploadEpisode");
  });

  it("blocks upload submit without a season and sends no upload request", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    renderShowPage();
    await screen.findByText("Alpha");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    expect(await within(dialog).findByRole("alert")).toHaveTextContent(/Choose a season/);
    expect(state.uploads).toEqual([]);
    expect(state.requestOrder).not.toContain("uploadEpisode");
  });

  it("blocks upload submit when New season is chosen but no name is given", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [alpha()] });
    renderShowPage();
    await screen.findByText("Alpha");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), "__new__");
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      /Enter a name for the new season/,
    );
    expect(state.uploads).toEqual([]);
    expect(state.seasonCreations).toEqual([]);
  });

  it("creates the new season first, then uploads with the returned season id", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [delta()] });
    useFetchCompatibleFormData();
    const { container } = renderShowPage();
    await screen.findByText("Delta");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), "__new__");
    await user.type(within(dialog).getByLabelText("New season name"), "Season 11");
    const fileInput = container.querySelector('input[type="file"]');
    expect(fileInput).not.toBeNull();
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: [new File(["audio"], "ep.wav", { type: "audio/wav" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    await waitFor(() => expect(state.uploads).toHaveLength(1));
    expect(state.requestOrder).toEqual(["createSeason", "uploadEpisode"]);
    const created = state.seasons.find((season) => season.name === "Season 11");
    expect(created).toBeDefined();
    expect(state.uploads[0].season_id).toBe(created?.id);
    expect(state.episodes.some((episode) => episode.id === NEW_EPISODE_ID)).toBe(true);
  });

  it("uploads into an existing season with its season_id", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({ seasons: [season7], episodes: [delta()] });
    useFetchCompatibleFormData();
    const { container } = renderShowPage();
    await screen.findByText("Delta");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), SEASON_ID);
    const fileInput = container.querySelector('input[type="file"]');
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: [new File(["audio"], "ep.wav", { type: "audio/wav" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    await waitFor(() => expect(state.uploads).toHaveLength(1));
    expect(state.requestOrder).toEqual(["uploadEpisode"]);
    expect(state.uploads).toEqual([{ season_id: SEASON_ID, title: "" }]);
  });

  it("shows an already-imported notice and stays put for a duplicate upload", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({
      seasons: [season7],
      episodes: [delta()],
      duplicateUpload: true,
    });
    useFetchCompatibleFormData();
    const { container } = renderShowPage();
    await screen.findByText("Delta");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), SEASON_ID);
    const fileInput = container.querySelector('input[type="file"]');
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: [new File(["audio"], "ep.wav", { type: "audio/wav" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    const notice = await screen.findByText(/already imported as/);
    expect(notice).toBeVisible();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    // Nothing new was imported: still exactly the one existing episode.
    expect(state.episodes).toHaveLength(1);
    const link = within(notice).getByRole("link", { name: "Delta" });
    expect(link).toHaveAttribute("href", "/episodes/dddddddd-dddd-4ddd-8ddd-dddddddddddd");
  });

  it("surfaces an upload failure after creating a new season and keeps the season", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({
      seasons: [season7],
      episodes: [delta()],
      uploadFails: true,
    });
    useFetchCompatibleFormData();
    const { container } = renderShowPage();
    await screen.findByText("Delta");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), "__new__");
    await user.type(within(dialog).getByLabelText("New season name"), "Season 12");
    const fileInput = container.querySelector('input[type="file"]');
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: [new File(["audio"], "ep.wav", { type: "audio/wav" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    expect(await within(dialog).findByRole("alert")).toBeVisible();
    expect(state.requestOrder).toEqual(["createSeason", "uploadEpisode"]);
    expect(state.seasons.map((season) => season.name)).toContain("Season 12");
  });

  it("retry after an upload failure reuses the just-created season instead of creating it again", async () => {
    const user = userEvent.setup();
    const state = serveShowResourcesApi({
      seasons: [season7],
      episodes: [delta()],
      uploadFailsOnce: true,
    });
    useFetchCompatibleFormData();
    const { container } = renderShowPage();
    await screen.findByText("Delta");

    await user.click(screen.getByRole("button", { name: /new episode/i }));
    const dialog = await screen.findByRole("dialog");
    await user.selectOptions(within(dialog).getByLabelText("Season"), "__new__");
    await user.type(within(dialog).getByLabelText("New season name"), "Season 12");
    const fileInput = container.querySelector('input[type="file"]');
    fireEvent.change(fileInput as HTMLInputElement, {
      target: { files: [new File(["audio"], "ep.wav", { type: "audio/wav" })] },
    });
    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    expect(await within(dialog).findByRole("alert")).toBeVisible();
    const created = state.seasons.find((season) => season.name === "Season 12");
    expect(created).toBeDefined();
    const seasonSelect = within(dialog).getByLabelText("Season");
    expect(within(seasonSelect).getByRole("option", { name: "Season 12" })).toBeInTheDocument();
    expect(seasonSelect).toHaveValue(created?.id);

    await user.click(within(dialog).getByRole("button", { name: /ingest episode/i }));

    await waitFor(() => expect(state.uploads).toHaveLength(2));
    expect(state.seasonCreations).toEqual(["Season 12"]);
    expect(state.requestOrder).toEqual(["createSeason", "uploadEpisode", "uploadEpisode"]);
    expect(state.uploads[0].season_id).toBe(created?.id);
    expect(state.uploads[1].season_id).toBe(created?.id);
  });
});
