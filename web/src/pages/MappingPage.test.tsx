import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { describe, expect, it } from "vitest";
import {
  EPISODE_ID,
  FACE_ID,
  FACE_TRACK_2_ID,
  makeCarryoverPreview,
  makeCarryoverPreviewRow,
  makeClusterSuggestion,
  makeEpisode,
  makeFaceCluster,
  makeFaceClusterSuggestion,
  makeFaceClusters,
  makeFaceConflict,
  makeFaceSuggestion,
  makeIdentityCandidate,
  makeIdentitySuggestions,
  makeJob,
  makeMatch,
  makePerson,
  makeSource,
  makeTrack,
  makeTurn,
  PERSON_ID,
} from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { CLEARED_MATCH, serveReviewApi } from "../test/review-api";
import { server } from "../test/server";
import { MappingPage } from "./MappingPage";

const DANA_ID = "55555555-5555-4555-8555-555555555555";
const NEXT_EPISODE_ID = "99999999-9999-4999-8999-999999999999";

/** A real navigation so the page sees a new `:id` without remounting. */
function EpisodeLink({ to }: { to: string }) {
  const navigate = useNavigate();
  return (
    <button type="button" onClick={() => navigate(to)}>
      Go to episode
    </button>
  );
}

function renderReviewPage(nextEpisodeId?: string) {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/mapping`]}>
      <ReactRouterUiProvider>
        {nextEpisodeId ? <EpisodeLink to={`/episodes/${nextEpisodeId}/mapping`} /> : null}
        <Routes>
          <Route path="/episodes/:id/mapping" element={<MappingPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

function queue(): HTMLElement {
  return screen.getByRole("listbox", { name: "Subject queue" });
}

function personPickerTrigger(): HTMLElement {
  // ui-components APG focus carrier: the closed searchable trigger is a
  // button; the input carries role="combobox" only while the popup is open.
  return screen.getByRole("button", { name: "Person" });
}

function personPicker(): HTMLElement {
  // ui-components 1.0.1 keeps the trigger overlay empty and renders the
  // visible value/chips as its sibling, so assert on the surface around them.
  return personPickerTrigger().parentElement as HTMLElement;
}

async function selectPerson(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(personPickerTrigger());
  const list = screen.getByRole("listbox", { name: "Person" });
  await user.click(within(list).getByRole("option", { name: new RegExp(name) }));
}

async function waitForCase() {
  await screen.findByRole("heading", { name: "Identity review" });
  await screen.findByRole("listbox", { name: "Subject queue" });
  await within(queue()).findByRole("option", { name: /SUBJECT 01/ });
}

describe("MappingPage saves and drafts", () => {
  it("writes once for one save action even when the stamp is clicked twice", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 })],
      writeDelayMs: 100,
    });
    renderReviewPage();
    await waitForCase();

    // The first subject is the only one, already fully evidenced: stamp it.
    await user.dblClick(screen.getByRole("button", { name: "Stamp identity" }));

    await waitFor(() => expect(api.writes).toBe(1));
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Moran stamped.",
      ),
    );
    // The guard held after the in-flight write settled too.
    expect(api.writes).toBe(1);
  });

  it("keeps a pending draft across selection changes and a write-triggered reload", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }), CLEARED_MATCH],
    });
    renderReviewPage();
    await waitForCase();

    // Edit subject 01's person without saving.
    await selectPerson(user, "Moran");
    expect(personPicker()).toHaveTextContent("Moran");

    // A plain re-render (switch subject and back) keeps the draft.
    const subjectOne = within(queue()).getByRole("option", { name: /SUBJECT 01/ });
    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 02/ }));
    await user.click(subjectOne);
    expect(personPicker()).toHaveTextContent("Moran");

    // Stamping subject 02 reloads the case file; the preserve guard must keep
    // subject 01's unsaved draft, including its edited person.
    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 02/ }));
    await user.click(screen.getByRole("button", { name: "Stamp identity" }));

    await waitFor(() =>
      expect(within(queue()).getByRole("option", { name: /SUBJECT 01/ })).toHaveAttribute(
        "aria-selected",
        "true",
      ),
    );
    expect(personPicker()).toHaveTextContent("Moran");
  });

  it("announces a failed stamp in the polite region with the API detail", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 })],
    });
    server.use(
      http.post("/api/episodes/:id/match", () =>
        HttpResponse.json({ code: "Conflict", detail: "the match is locked" }, { status: 409 }),
      ),
    );
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole("button", { name: "Stamp identity" }));

    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Stamp failed for Moran: the match is locked",
      ),
    );
    expect(screen.getByText("the match is locked")).toBeInTheDocument();
  });

  it("re-announces an identical consecutive failure in the polite region", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 })],
    });
    server.use(
      http.post("/api/episodes/:id/match", () =>
        HttpResponse.json({ code: "Conflict", detail: "the match is locked" }, { status: 409 }),
      ),
    );
    renderReviewPage();
    await waitForCase();

    const region = screen.getByRole("status", { name: "Review updates" });

    await user.click(screen.getByRole("button", { name: "Stamp identity" }));
    await waitFor(() =>
      expect(region).toHaveTextContent("Stamp failed for Moran: the match is locked"),
    );
    const firstAnnouncement = region.firstElementChild;
    expect(firstAnnouncement).not.toBeNull();

    // The same 409 twice must render a fresh live-region node: React would
    // otherwise bail out on the identical state value and stay silent.
    await user.click(screen.getByRole("button", { name: "Stamp identity" }));
    await waitFor(() => expect(region.firstElementChild).not.toBe(firstAnnouncement));
    expect(region).toHaveTextContent("Stamp failed for Moran: the match is locked");
  });
});

describe("MappingPage suggestions", () => {
  const dana = makePerson({ id: DANA_ID, name: "Dana", role: "guest" });

  function suggestionsFor(cluster: string) {
    return makeIdentitySuggestions({
      clusters: [
        makeClusterSuggestion({
          cluster,
          voice_candidates: [
            makeIdentityCandidate({
              person_id: DANA_ID,
              person_name: "Dana",
              score: 0.83,
            }),
          ],
          face_suggestions: [makeFaceSuggestion({ face_track_id: FACE_ID })],
        }),
      ],
    });
  }

  it("Use fills only the person draft, writes nothing, and Stamp sends it without a face pick", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [
        makeMatch({
          cluster: "SPEAKER_01",
          turn_count: 1,
          duration_s: 10,
          voiceprint: true,
        }),
      ],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 0, end_s: 10 })],
      people: [makePerson(), dana],
      suggestions: suggestionsFor("SPEAKER_01"),
    });
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole("button", { name: /Use Dana/ }));
    expect(personPicker()).toHaveTextContent("Dana");
    expect(api.writes).toBe(0);

    // The face-suggestion row and the contact-sheet picker are gone from the
    // voice flow: face evidence attaches to the person separately.
    expect(screen.queryByRole("button", { name: /Use face/ })).not.toBeInTheDocument();
    expect(screen.queryByText(/Contact sheet/)).not.toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Face candidates" })).not.toBeInTheDocument();

    const stamp = screen.getByRole("button", { name: "Stamp identity" });
    await waitFor(() => expect(stamp).toBeEnabled());
    await user.click(stamp);

    await waitFor(() => expect(api.writes).toBe(1));
    expect(api.lastWrite).toEqual({
      cluster: "SPEAKER_01",
      person_id: DANA_ID,
      face_track_id: null,
      confirmed: true,
    });
  });

  it("keeps a dismissal across subject switches for the page session", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }), CLEARED_MATCH],
      turns: [
        makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
        makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 }),
      ],
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({ cluster: "SPEAKER_00" }),
          makeClusterSuggestion({ cluster: "SPEAKER_01" }),
        ],
      }),
    });
    renderReviewPage();
    await waitForCase();

    expect(screen.getByRole("group", { name: "Suggestions" })).toBeInTheDocument();
    await user.click(
      screen.getByRole("button", {
        name: "Dismiss suggestions for SUBJECT 01",
      }),
    );
    expect(screen.queryByRole("group", { name: "Suggestions" })).not.toBeInTheDocument();

    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 02/ }));
    expect(screen.getByRole("group", { name: "Suggestions" })).toBeInTheDocument();

    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 01/ }));
    expect(screen.queryByRole("group", { name: "Suggestions" })).not.toBeInTheDocument();
  });

  it("still loads and stamps when the suggestions endpoint fails", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 0, end_s: 10 })],
    });
    server.use(
      http.get("/api/episodes/:id/matches/suggestions", () =>
        HttpResponse.json({ detail: "suggestions exploded" }, { status: 500 }),
      ),
    );
    renderReviewPage();
    await waitForCase();

    expect(await screen.findByText("Suggestions unavailable")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Stamp identity" }));
    await waitFor(() => expect(api.writes).toBe(1));
  });

  it("clears dismissals when the episode changes", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 0, end_s: 10 })],
      suggestions: makeIdentitySuggestions({
        clusters: [makeClusterSuggestion({ cluster: "SPEAKER_01" })],
      }),
    });
    renderReviewPage(NEXT_EPISODE_ID);
    await waitForCase();

    await user.click(
      screen.getByRole("button", {
        name: "Dismiss suggestions for SUBJECT 01",
      }),
    );
    expect(screen.queryByRole("group", { name: "Suggestions" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Go to episode" }));

    expect(await screen.findByRole("group", { name: "Suggestions" })).toBeInTheDocument();
  });
});

describe("MappingPage status badges", () => {
  const oneTurn = [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })];

  async function sheet(): Promise<HTMLElement> {
    return screen.findByRole("region", { name: "SUBJECT 01 case file" });
  }

  // One render smoke only: every badge state is owned by the draftStatusFor
  // unit tests in review.test.ts. Here we only pin that the sheet header and
  // the identity panel agree on the badge they render.
  it("shows the same badge in both the sheet header and the identity panel (smoke)", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: oneTurn,
    });
    renderReviewPage();
    await waitForCase();

    expect(within(await sheet()).getAllByText("Unreviewed")).toHaveLength(2);
  });
});

describe("MappingPage export job", () => {
  function serveExportJob(status: "running" | "failed", message: string) {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
    });
    server.use(
      http.get("/api/jobs", () =>
        HttpResponse.json({
          items: [makeJob({ kind: "export_labels", status, progress: 0.5, message })],
          total: 1,
          limit: 100,
          offset: 0,
        }),
      ),
    );
  }

  it("labels a running export job and hides its backend message", async () => {
    serveExportJob("running", "track without embedding");
    renderReviewPage();
    await waitForCase();

    // Status/progress shown loosely; raw backend message (and its mapped
    // wording, owned by errors.test.ts) stays hidden while running.
    const label = await screen.findByText(/Running/);
    expect(label.textContent).toMatch(/50%/);
    expect(screen.queryByText("track without embedding")).not.toBeInTheDocument();
    expect(screen.queryByText(/no face data/i)).not.toBeInTheDocument();
  });

  it("shows the operator-mapped message for a failed export job", async () => {
    serveExportJob("failed", "track without embedding");
    renderReviewPage();
    await waitForCase();

    const label = await screen.findByText(/Failed/);
    expect(label.textContent).toMatch(/50%/);
    expect(screen.getByText(/no face data/i)).toBeInTheDocument();
    expect(screen.queryByText("track without embedding")).not.toBeInTheDocument();
  });
});

describe("MappingPage split", () => {
  it("splits a turn into a new subject, selects it and announces the outcome", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 2, duration_s: 20 })],
      turns: [
        makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
        makeTurn({ id: "turn-b", cluster: "SPEAKER_00", start_s: 20, end_s: 30 }),
        makeTurn({ id: "turn-c", cluster: "SPEAKER_01", start_s: 40, end_s: 50 }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole("button", { name: /Split subject/ }));
    await user.click(screen.getByRole("checkbox", { name: /0:20/ }));
    await user.click(screen.getByRole("button", { name: "Split subject" }));

    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Subject split into SUBJECT 02.",
      ),
    );
    expect(api.splits).toEqual([{ cluster: "SPEAKER_00", turn_ids: ["turn-b"] }]);
    // The reloaded case file contains the new cluster and it is selected:
    // its sheet header names the subject code (not the raw cluster) and
    // its queue row (now SUBJECT 02) is active.
    const sheet = await screen.findByRole("region", {
      name: "SUBJECT 02 case file",
    });
    expect(within(sheet).getByText("SUBJECT 02")).toBeInTheDocument();
    expect(within(sheet).queryByText(/SPEAKER_00:s1/)).not.toBeInTheDocument();
    await waitFor(() =>
      expect(within(queue()).getByRole("option", { name: /SUBJECT 02/ })).toHaveAttribute(
        "aria-selected",
        "true",
      ),
    );
  });
});

describe("MappingPage dedicated mics", () => {
  it("shows the mic label, prefills the unique person, and stamps voice without a face pick", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [
        makeMatch({
          cluster: "mic:host",
          mic_key: "host",
          turn_count: 1,
          duration_s: 10,
        }),
      ],
      turns: [makeTurn({ id: "turn-mic", cluster: "mic:host", start_s: 0, end_s: 10 })],
      people: [makePerson({ mics: [{ track_title: "Host", gain_db: null }] })],
    });
    renderReviewPage();
    await waitForCase();

    const row = within(queue()).getByRole("option", { name: /HOST/ });
    expect(row).toHaveTextContent("HOST");
    expect(row).toHaveTextContent("SUBJECT 01");
    expect(row).toHaveTextContent("Dedicated mic");

    const sheet = await screen.findByRole("region", { name: "SUBJECT 01 case file" });
    expect(within(sheet).getByRole("heading", { name: "HOST" })).toBeInTheDocument();
    expect(within(sheet).getByText("Dedicated mic")).toBeInTheDocument();

    // Prefilled from the unique mic-title match, but never auto-confirmed.
    expect(personPicker()).toHaveTextContent("Moran");
    expect(api.writes).toBe(0);

    const stamp = screen.getByRole("button", { name: "Stamp identity" });
    await waitFor(() => expect(stamp).toBeEnabled());
    await user.click(stamp);

    await waitFor(() => expect(api.writes).toBe(1));
    expect(api.lastWrite).toEqual({
      cluster: "mic:host",
      person_id: PERSON_ID,
      face_track_id: null,
      confirmed: true,
    });
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(/stamped\./),
    );
  });

  it("does not prefill when the mic key matches two people", async () => {
    serveReviewApi({
      matches: [
        makeMatch({
          cluster: "mic:host",
          mic_key: "host",
          turn_count: 1,
          duration_s: 10,
        }),
      ],
      turns: [makeTurn({ id: "turn-mic", cluster: "mic:host", start_s: 0, end_s: 10 })],
      people: [
        makePerson({ name: "Host" }),
        makePerson({ id: DANA_ID, name: "Dana", aliases: ["host"] }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    expect(personPicker()).toHaveTextContent("Unassigned");
  });

  it("does not prefill over a filed person", async () => {
    serveReviewApi({
      matches: [
        makeMatch({
          cluster: "mic:host",
          mic_key: "host",
          person_id: DANA_ID,
          person_name: "Dana",
          turn_count: 1,
          duration_s: 10,
        }),
      ],
      turns: [makeTurn({ id: "turn-mic", cluster: "mic:host", start_s: 0, end_s: 10 })],
      people: [
        makePerson({ mics: [{ track_title: "Host", gain_db: null }] }),
        makePerson({ id: DANA_ID, name: "Dana" }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    expect(personPicker()).toHaveTextContent("Dana");
  });

  it("stamps voice alone and preserves a legacy face track on the row", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [
        makeMatch({
          cluster: "SPEAKER_00",
          face_track_id: FACE_ID,
          turn_count: 1,
          duration_s: 10,
          voiceprint: true,
        }),
      ],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      people: [makePerson(), makePerson({ id: DANA_ID, name: "Dana", role: "guest" })],
    });
    renderReviewPage();
    await waitForCase();

    await selectPerson(user, "Dana");
    expect(await screen.findByText(/No face attached to Dana/)).toBeInTheDocument();
    expect(screen.queryByText(/Contact sheet/)).not.toBeInTheDocument();

    const stamp = screen.getByRole("button", { name: "Stamp identity" });
    await waitFor(() => expect(stamp).toBeEnabled());
    await user.click(stamp);

    await waitFor(() => expect(api.writes).toBe(1));
    expect(api.lastWrite).toEqual({
      cluster: "SPEAKER_00",
      person_id: DANA_ID,
      face_track_id: FACE_ID,
      confirmed: true,
    });
  });
});

describe("MappingPage face clusters", () => {
  const dana = makePerson({ id: DANA_ID, name: "Dana", role: "guest" });

  function faceQueueList(): HTMLElement {
    return screen.getByRole("listbox", { name: "Face cluster queue" });
  }

  async function openFaceSheet(user: ReturnType<typeof userEvent.setup>, label: string) {
    await user.click(within(faceQueueList()).getByRole("option", { name: new RegExp(label) }));
    return screen.findByRole("region", { name: `${label} face cluster` });
  }

  it("assigns a person to the whole cluster from its sheet", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      people: [makePerson(), dana],
    });
    renderReviewPage();
    await waitForCase();

    const row = within(faceQueueList()).getByRole("option", { name: /FC1/ });
    expect(row).toHaveTextContent("Unidentified");

    const sheet = await openFaceSheet(user, "FC1");
    // The face sheet replaces the subject sheet.
    expect(screen.queryByRole("region", { name: "SUBJECT 01 case file" })).not.toBeInTheDocument();

    await selectPerson(user, "Dana");
    await user.click(within(sheet).getByRole("button", { name: "Stamp assignment" }));

    await waitFor(() =>
      expect(api.faceAssigns).toEqual([{ key: "fc1", person_id: DANA_ID, confirmed: true }]),
    );
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face cluster FC1 stamped to Dana.",
      ),
    );
    expect(within(faceQueueList()).getByRole("option", { name: /FC1/ })).toHaveTextContent("Dana");
  });

  it("selecting a subject replaces the face sheet", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
    });
    renderReviewPage();
    await waitForCase();

    await openFaceSheet(user, "FC1");
    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 01/ }));

    expect(await screen.findByRole("region", { name: "SUBJECT 01 case file" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "FC1 face cluster" })).not.toBeInTheDocument();
  });

  it("withdraws the assignment", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      faceClusters: makeFaceClusters({
        clusters: [
          makeFaceCluster({
            person_id: PERSON_ID,
            person_name: "Moran",
            confirmed: true,
          }),
        ],
      }),
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    await user.click(within(sheet).getByRole("button", { name: /Withdraw assignment/ }));

    await waitFor(() =>
      expect(api.faceAssigns).toEqual([{ key: "fc1", person_id: null, confirmed: false }]),
    );
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face assignment withdrawn for FC1.",
      ),
    );
    expect(within(faceQueueList()).getByRole("option", { name: /FC1/ })).toHaveTextContent(
      "Unidentified",
    );
  });

  it("does not run auto-assign when the fit reports it disabled", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      faceAutoAssignEnabled: false,
    });
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole("button", { name: "Auto-assign faces" }));

    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Auto-assign is disabled on the face model",
      ),
    );
    expect(api.faceFits).toBe(1);
    expect(api.faceAutoAssignRuns).toBe(0);
  });
  it("merges with another cluster via the merge dialog", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({
          id: FACE_TRACK_2_ID,
          cluster: "FACE_01",
          source_id: "source-cam",
          start_s: 20,
          end_s: 30,
        }),
      ],
      sources: [
        makeSource({ id: "source-mic", kind: "mic", key: "host" }),
        makeSource({ id: "source-cam", kind: "camera", key: "cam2" }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    await user.click(within(sheet).getByRole("button", { name: /Merge with/ }));
    await user.click(screen.getByRole("radio", { name: /FC2/ }));
    await user.click(screen.getByRole("button", { name: "Merge into FC2" }));

    await waitFor(() => expect(api.faceMerges).toEqual([{ from_key: "fc1", into_key: "fc2" }]));
    // The mock renumbers keys by group order (like the backend): the merged
    // cluster is now first, so its fresh key is FC1, not the pre-merge FC2.
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face clusters merged into FC1.",
      ),
    );
    expect(await screen.findByRole("region", { name: "FC1 face cluster" })).toBeInTheDocument();
  });

  it("splits selected tracks into a new cluster via the split dialog", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_00", start_s: 30, end_s: 40 }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    await user.click(within(sheet).getByRole("button", { name: /^Split…/ }));
    await user.click(screen.getByRole("checkbox", { name: /0:30/ }));
    await user.click(screen.getByRole("button", { name: "Split face cluster" }));

    await waitFor(() =>
      expect(api.faceSplits).toEqual([{ cluster_key: "fc1", track_ids: [FACE_TRACK_2_ID] }]),
    );
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face cluster FC1 split into FC2.",
      ),
    );
    expect(await screen.findByRole("region", { name: "FC2 face cluster" })).toBeInTheDocument();
  });

  it("excludes a phantom track and re-includes it", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_00", start_s: 30, end_s: 40 }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    await user.click(within(sheet).getByRole("button", { name: /Exclude track at 0:30/ }));

    await waitFor(() =>
      expect(api.faceExcludes).toEqual([{ track_id: FACE_TRACK_2_ID, excluded: true }]),
    );
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face track excluded.",
      ),
    );

    // Membership changed, so the sheet remounted: re-find it before acting.
    const sheetAfterExclude = await screen.findByRole("region", {
      name: "FC1 face cluster",
    });
    const reinState = await within(sheetAfterExclude).findByRole("button", {
      name: /Re-include track at 0:30/,
    });
    await user.click(reinState);

    await waitFor(() =>
      expect(api.faceExcludes).toEqual([
        { track_id: FACE_TRACK_2_ID, excluded: true },
        { track_id: FACE_TRACK_2_ID, excluded: false },
      ]),
    );
    const sheetAfterReinclude = await screen.findByRole("region", {
      name: "FC1 face cluster",
    });
    expect(
      await within(sheetAfterReinclude).findByRole("button", {
        name: /Exclude track at 0:30/,
      }),
    ).toBeInTheDocument();
  });

  it("shows suggestion reasons and one-click merges, with a conflict warning", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_01", start_s: 20, end_s: 30 }),
      ],
      faceClusters: makeFaceClusters({
        clusters: [
          makeFaceCluster(),
          makeFaceCluster({
            key: "fc2",
            track_ids: [FACE_TRACK_2_ID],
            representative_track_id: FACE_TRACK_2_ID,
          }),
        ],
        suggestions: [
          makeFaceClusterSuggestion({
            reasons: ["same seat on both cameras", "similar angle"],
          }),
        ],
        conflicts: [makeFaceConflict({ track_ids: [FACE_ID] })],
      }),
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    expect(within(sheet).getByText(/Conflict/)).toBeInTheDocument();
    expect(within(sheet).getByText("same seat on both cameras")).toBeInTheDocument();
    expect(within(sheet).getByText(/avg cosine 0\.720/)).toBeInTheDocument();

    await user.click(within(sheet).getByRole("button", { name: "Merge FC1 with FC2" }));

    await waitFor(() => expect(api.faceMerges).toEqual([{ from_key: "fc1", into_key: "fc2" }]));
    // Renumbered by group order after the merge: the merged cluster is FC1.
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face clusters merged into FC1.",
      ),
    );
  });

  it("clears the face sheet when excluding the sole track renumbers the next cluster into its key", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_01", start_s: 20, end_s: 30 }),
      ],
      people: [makePerson(), dana],
      faceClusters: makeFaceClusters({
        clusters: [
          makeFaceCluster(),
          makeFaceCluster({
            key: "fc2",
            track_ids: [FACE_TRACK_2_ID],
            representative_track_id: FACE_TRACK_2_ID,
            person_id: DANA_ID,
            person_name: "Dana",
            confirmed: true,
          }),
        ],
      }),
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    // A stale draft choice on FC1 must never survive onto another cluster.
    await selectPerson(user, "Dana");
    await user.click(within(sheet).getByRole("button", { name: /Exclude track at 0:00/ }));

    await waitFor(() => expect(api.faceExcludes).toEqual([{ track_id: FACE_ID, excluded: true }]));
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face track excluded.",
      ),
    );

    // FC1 vanished and Dana's old FC2 renumbered into the FC1 key. The
    // selection must clear (subject sheet back), not land on that cluster
    // with FC1's stale Dana draft ready to stamp.
    expect(await screen.findByRole("region", { name: "SUBJECT 01 case file" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: /face cluster/ })).not.toBeInTheDocument();
    expect(api.faceAssigns).toEqual([]);
    expect(within(faceQueueList()).getByRole("option", { name: /FC1/ })).toHaveTextContent("Dana");
  });

  it("disables every face-sheet action while a suggestion merge is in flight", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_01", start_s: 20, end_s: 30 }),
      ],
      faceMergeDelayMs: 250,
      faceClusters: makeFaceClusters({
        clusters: [
          makeFaceCluster({
            person_id: PERSON_ID,
            person_name: "Moran",
            confirmed: true,
          }),
          makeFaceCluster({
            key: "fc2",
            track_ids: [FACE_TRACK_2_ID],
            representative_track_id: FACE_TRACK_2_ID,
          }),
        ],
        suggestions: [makeFaceClusterSuggestion()],
      }),
    });
    renderReviewPage();
    await waitForCase();

    const sheet = await openFaceSheet(user, "FC1");
    await user.click(within(sheet).getByRole("button", { name: "Merge FC1 with FC2" }));

    // The page save slot holds for the whole write+reload: no concurrent
    // action can act on keys the merge is about to renumber.
    await waitFor(() =>
      expect(within(sheet).getByRole("button", { name: "Merge FC1 with FC2" })).toBeDisabled(),
    );
    expect(within(sheet).getByRole("button", { name: /Withdraw assignment/ })).toBeDisabled();
    expect(within(sheet).getByRole("button", { name: "Stamp assignment" })).toBeDisabled();
    expect(within(sheet).getByRole("button", { name: /Merge with/ })).toBeDisabled();
    expect(within(sheet).getByRole("button", { name: /^Split…/ })).toBeDisabled();
    expect(within(sheet).getByRole("button", { name: /Exclude track/ })).toBeDisabled();

    await waitFor(() => expect(api.faceMerges).toEqual([{ from_key: "fc1", into_key: "fc2" }]));
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Face clusters merged into FC1.",
      ),
    );
    expect(api.faceMerges).toHaveLength(1);
  });
});

describe("MappingPage stale responses", () => {
  it("ignores episode A resolving after navigation to B, and keeps B loading", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
    });
    type EpisodeFixture = ReturnType<typeof makeEpisode>;
    const pending = new Map<
      string,
      { promise: Promise<EpisodeFixture>; resolve: (episode: EpisodeFixture) => void }
    >();
    server.use(
      http.get("/api/episodes/:id", async ({ params }) => {
        let resolve: (episode: EpisodeFixture) => void = () => {};
        const promise = new Promise<EpisodeFixture>((res) => {
          resolve = res;
        });
        pending.set(String(params.id), { promise, resolve });
        return HttpResponse.json(await promise);
      }),
    );
    renderReviewPage(NEXT_EPISODE_ID);

    await waitFor(() => expect(pending.has(EPISODE_ID)).toBe(true));
    await user.click(screen.getByRole("button", { name: "Go to episode" }));
    await waitFor(() => expect(pending.has(NEXT_EPISODE_ID)).toBe(true));

    // Slow A resolves after the user is already on B: its data must not
    // overwrite B, and its `finally` must not clear B's loading state.
    await act(async () => {
      pending.get(EPISODE_ID)?.resolve(makeEpisode());
    });
    await act(async () => {
      for (let i = 0; i < 50; i += 1) await Promise.resolve();
      await new Promise((resolve) => setTimeout(resolve, 0));
      for (let i = 0; i < 50; i += 1) await Promise.resolve();
    });
    expect(screen.getByText("Loading case file…")).toBeVisible();
    expect(screen.queryByText("Pilot")).not.toBeInTheDocument();

    await act(async () => {
      pending
        .get(NEXT_EPISODE_ID)
        ?.resolve(makeEpisode({ id: NEXT_EPISODE_ID, title: "Next episode" }));
    });
    await waitForCase();
    expect(screen.getAllByText("Next episode").length).toBeGreaterThan(0);
    expect(screen.queryByText("Pilot")).not.toBeInTheDocument();
    expect(screen.queryByText("Loading case file…")).not.toBeInTheDocument();
  });
});

describe("MappingPage mic carry-over", () => {
  it("gates confirm on attestation and posts only the selected pairs", async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [makeMatch({ cluster: "mic:host", mic_key: "host", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-mic", cluster: "mic:host", start_s: 0, end_s: 10 })],
      carryoverPreview: makeCarryoverPreview({
        rows: [
          makeCarryoverPreviewRow(),
          makeCarryoverPreviewRow({
            cluster: "mic:guest",
            mic_key: "guest",
            stream_index: 2,
            proposed_person_id: DANA_ID,
            proposed_person_name: "Dana",
            template_person_id: DANA_ID,
            template_person_name: "Dana",
            title_person_id: PERSON_ID,
            title_person_name: "Moran",
            tier: "conflict",
            reason: "Template names Dana but the mic title names Moran.",
            precheckable: false,
          }),
        ],
      }),
    });
    renderReviewPage();
    await waitForCase();

    expect(await screen.findByText(/Carry over mic mapping from Episode 10/)).toBeInTheDocument();
    expect(screen.getByText("Template and title agree")).toBeInTheDocument();
    expect(screen.getByText("Conflict")).toBeInTheDocument();
    expect(api.writes).toBe(0);
    expect(api.carryoverWrites).toEqual([]);

    const confirm = screen.getByRole("button", { name: "Confirm selected mappings" });
    expect(confirm).toBeDisabled();

    await user.click(
      screen.getByRole("checkbox", { name: /Same cast and mic seating as Episode 10/ }),
    );
    expect(confirm).toBeEnabled();
    await user.click(confirm);

    await waitFor(() => expect(api.carryoverWrites).toHaveLength(1));
    expect(api.carryoverWrites[0]).toEqual({
      attested: true,
      selections: [{ cluster: "mic:host", person_id: PERSON_ID }],
    });
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
        "Carried over 1 mic mapping from Episode 10.",
      ),
    );
  });

  it("shows no panel when the preview abstains with no template", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      carryoverPreview: makeCarryoverPreview({
        template_episode_id: null,
        template_episode_title: null,
        rows: [],
      }),
    });
    renderReviewPage();
    await waitForCase();

    expect(screen.queryByText(/Carry over mic mapping/)).not.toBeInTheDocument();
  });
});

describe("MappingPage fix round 2 regressions", () => {
  it("reloads the case file when the first job completes after mounting with none succeeded", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
    });
    let succeeded = false;
    server.use(
      http.get("/api/jobs", () =>
        HttpResponse.json({
          items: [
            makeJob({ status: succeeded ? "succeeded" : "running", progress: succeeded ? 1 : 0.5 }),
          ],
          total: 1,
          limit: 100,
          offset: 0,
        }),
      ),
    );
    renderReviewPage();
    await waitForCase();
    expect(within(queue()).queryByRole("option", { name: /SUBJECT 02/ })).not.toBeInTheDocument();

    // The finished analysis lands a second subject on the server, and the
    // job flips to succeeded. The next jobs poll must reload the case file:
    // an observed empty completed set is a real observation, not "unprimed".
    server.use(
      http.get("/api/episodes/:id/matches", () =>
        HttpResponse.json([
          makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }),
          makeMatch({ cluster: "SPEAKER_01", turn_count: 1, duration_s: 10 }),
        ]),
      ),
      http.get("/api/episodes/:id/turns", () =>
        HttpResponse.json({
          items: [
            makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
            makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 }),
          ],
          total: 2,
          limit: 500,
          offset: 0,
        }),
      ),
    );
    succeeded = true;

    expect(
      await within(queue()).findByRole("option", { name: /SUBJECT 02/ }, { timeout: 6000 }),
    ).toBeInTheDocument();
  });

  it("preserves dirty drafts when a preserveDrafts reload lands out of order (staggered reads)", async () => {
    const user = userEvent.setup();
    let liveMatches = [
      makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }),
      CLEARED_MATCH,
    ];
    const api = serveReviewApi({
      matches: liveMatches,
      turns: [
        makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
        makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 }),
      ],
    });
    // Stagger: once gated, the matches read resolves in a later macrotask
    // than every other refetch, so intermediate renders flush with the
    // other queries already fresh. Same-microtask mocks would mask this.
    let gated = false;
    server.use(
      http.get("/api/episodes/:id/matches", async () => {
        if (gated) await new Promise((resolve) => setTimeout(resolve, 250));
        return HttpResponse.json(liveMatches);
      }),
    );
    renderReviewPage();
    await waitForCase();

    await selectPerson(user, "Moran");
    expect(personPicker()).toHaveTextContent("Moran");

    gated = true;
    await user.click(within(queue()).getByRole("option", { name: /SUBJECT 02/ }));
    await user.click(screen.getByRole("button", { name: "Stamp identity" }));
    await waitFor(() => expect(api.writes).toBe(1));
    liveMatches = [
      liveMatches[0] as (typeof liveMatches)[number],
      { ...CLEARED_MATCH, confirmed: true },
    ];

    await waitFor(
      () =>
        expect(within(queue()).getByRole("option", { name: /SUBJECT 01/ })).toHaveAttribute(
          "aria-selected",
          "true",
        ),
      { timeout: 4000 },
    );
    // The pending draft on SUBJECT 01 survived the out-of-order reload.
    expect(personPicker()).toHaveTextContent("Moran");
    expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
      "Moran stamped.",
    );
  });

  it("applies faceKeyAfter after the face-clusters read lands late (staggered)", async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 })],
      tracks: [
        makeTrack(),
        makeTrack({ id: FACE_TRACK_2_ID, cluster: "FACE_00", start_s: 30, end_s: 40 }),
      ],
    });
    let gated = false;
    let overview = makeFaceClusters({
      clusters: [
        makeFaceCluster({
          key: "fc1",
          track_ids: [FACE_ID, FACE_TRACK_2_ID],
          representative_track_id: FACE_ID,
          source_keys: ["host"],
        }),
      ],
    });
    // Two-stage stagger: the matches read lands after one macrotask (60ms)
    // while face-clusters is held for 500ms, forcing a render flush with
    // the core signature changed but the face list still stale.
    server.use(
      http.get("/api/episodes/:id/matches", async () => {
        if (gated) await new Promise((resolve) => setTimeout(resolve, 60));
        return HttpResponse.json([
          makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }),
        ]);
      }),
      http.get("/api/episodes/:id/face-clusters", async () => {
        if (gated) await new Promise((resolve) => setTimeout(resolve, 500));
        return HttpResponse.json(overview);
      }),
    );
    renderReviewPage();
    await waitForCase();

    const faceQueueList = screen.getByRole("listbox", { name: "Face cluster queue" });
    await user.click(within(faceQueueList).getByRole("option", { name: /FC1/ }));
    const sheet = await screen.findByRole("region", { name: "FC1 face cluster" });

    gated = true;
    await user.click(within(sheet).getByRole("button", { name: /^Split…/ }));
    await user.click(screen.getByRole("checkbox", { name: /0:30/ }));
    await user.click(screen.getByRole("button", { name: "Split face cluster" }));
    // The fresh overview (with the new FC2 the split created) lands late;
    // resolving faceKeyAfter against the stale list would drop the selection.
    overview = makeFaceClusters({
      clusters: [
        makeFaceCluster({
          key: "fc1",
          track_ids: [FACE_ID],
          representative_track_id: FACE_ID,
          source_keys: ["host"],
        }),
        makeFaceCluster({
          key: "fc2",
          track_ids: [FACE_TRACK_2_ID],
          representative_track_id: FACE_TRACK_2_ID,
          source_keys: ["host"],
        }),
      ],
    });

    // Mid-load (matches landed, face-clusters still gated): the selection
    // must not have been resolved yet against the stale face list — the
    // FC1 sheet stays put until every read settles.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 200));
    });
    // (Text query, not role: the closing split dialog may still aria-hide
    // the sheet for a frame; presence of the sheet body is the signal.)
    expect(screen.queryByText("Member tracks")).not.toBeNull();

    await waitFor(
      () =>
        expect(screen.getByRole("status", { name: "Review updates" })).toHaveTextContent(
          "Face cluster FC1 split into FC2.",
        ),
      { timeout: 4000 },
    );
    expect(await screen.findByRole("region", { name: "FC2 face cluster" })).toBeInTheDocument();
  });
});
