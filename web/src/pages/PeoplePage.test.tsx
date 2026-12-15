import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { Person, PersonDetail } from "../api/types";
import {
  makeFaceprint,
  makePerson,
  makePersonDetail,
  makeShow,
  makeVoiceprint,
  PERSON_ID,
  SHOW_ID,
} from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { PeoplePage } from "./PeoplePage";

const OTHER_PERSON_ID = "55555555-5555-4555-8555-555555555555";

interface PeopleApiState {
  people: Person[];
  patches: Array<Record<string, unknown>>;
  deletes: string[];
  listCalls: number;
}

function servePeopleApi({
  people,
  detail,
  deleteErrorDetail,
}: {
  people: Person[];
  detail?: PersonDetail;
  deleteErrorDetail?: string;
}): PeopleApiState {
  const state: PeopleApiState = { people: [...people], patches: [], deletes: [], listCalls: 0 };
  const personDetail =
    detail ??
    makePersonDetail({ id: people[0]?.id ?? PERSON_ID, name: people[0]?.name ?? "Moran" });

  server.use(
    http.get("/api/shows/:id", () => HttpResponse.json(makeShow())),
    http.get("/api/people", () => {
      state.listCalls += 1;
      return HttpResponse.json({
        items: state.people,
        total: state.people.length,
        limit: 500,
        offset: 0,
      });
    }),
    http.get("/api/people/:id", () => HttpResponse.json(personDetail)),
    http.patch("/api/people/:id", async ({ params, request }) => {
      const body = (await request.json()) as Record<string, unknown>;
      state.patches.push(body);
      const row = state.people.find((person) => person.id === String(params.id));
      if (!row) {
        return HttpResponse.json({ detail: "person not found" }, { status: 404 });
      }
      if (typeof body.name === "string") row.name = body.name;
      if (typeof body.role === "string") row.role = body.role;
      if (Array.isArray(body.aliases)) row.aliases = body.aliases as string[];
      if ("consent" in body) row.consent = body.consent as Record<string, unknown>;
      return HttpResponse.json(row);
    }),
    http.delete("/api/people/:id", ({ params }) => {
      if (deleteErrorDetail) {
        return HttpResponse.json({ detail: deleteErrorDetail }, { status: 500 });
      }
      state.deletes.push(String(params.id));
      state.people = state.people.filter((person) => person.id !== String(params.id));
      return new HttpResponse(null, { status: 204 });
    }),
  );
  return state;
}

function renderPeoplePage() {
  return render(
    <MemoryRouter initialEntries={[`/shows/${SHOW_ID}/people`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/shows/:id/people" element={<PeoplePage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe("PeoplePage", () => {
  it("edits a person via PATCH with trimmed name/role/aliases and no consent", async () => {
    const user = userEvent.setup();
    const state = servePeopleApi({
      people: [makePerson({ aliases: ["Mo"] })],
    });
    renderPeoplePage();

    await screen.findByText("Moran");
    await user.click(screen.getByRole("button", { name: "Edit" }));

    expect(await screen.findByText("Edit person")).toBeInTheDocument();
    expect(screen.queryByLabelText(/Consent granted/)).not.toBeInTheDocument();

    const nameInput = screen.getByLabelText("Name");
    await user.clear(nameInput);
    await user.type(nameInput, "  Moran Levy ");
    const roleInput = screen.getByLabelText("Role");
    await user.clear(roleInput);
    await user.type(roleInput, " co-host ");
    const aliasesInput = screen.getByLabelText(/Aliases/);
    await user.clear(aliasesInput);
    await user.type(aliasesInput, " Mo, Levy , , M ");

    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Moran Levy")).toBeInTheDocument();
    expect(state.patches).toHaveLength(1);
    expect(state.patches[0]).toEqual({
      name: "Moran Levy",
      role: "co-host",
      aliases: ["Mo", "Levy", "M"],
    });
    expect(state.patches[0]).not.toHaveProperty("consent");
  });

  it("deletes a person after confirmation, removes the row in place and clears the selection", async () => {
    const user = userEvent.setup();
    const state = servePeopleApi({
      people: [makePerson(), makePerson({ id: OTHER_PERSON_ID, name: "Dana", role: "guest" })],
    });
    renderPeoplePage();

    await screen.findByText("Moran");
    await user.click(screen.getByRole("button", { name: /Moran/ }));
    await waitFor(() => {
      expect(screen.queryByText("Nothing selected")).not.toBeInTheDocument();
    });

    const moranRow = screen.getAllByText("Moran")[0].closest("li") as HTMLElement;
    await user.click(within(moranRow).getByRole("button", { name: "Delete" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("Delete Moran?")).toBeInTheDocument();
    expect(
      within(dialog).getByText(/Episode matches that name them are deleted too/),
    ).toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Delete Moran" }));

    await waitFor(() => {
      expect(screen.queryByText("Moran")).not.toBeInTheDocument();
    });
    expect(state.deletes).toEqual([PERSON_ID]);
    // In-place removal: no roster reload (only the initial load fetched).
    expect(state.listCalls).toBe(1);
    expect(screen.getByText("Dana")).toBeInTheDocument();
    expect(screen.getByText("Nothing selected")).toBeInTheDocument();
  });

  it("surfaces a delete server error inline and keeps the person", async () => {
    const user = userEvent.setup();
    servePeopleApi({
      people: [makePerson()],
      deleteErrorDetail: "could not delete the person",
    });
    renderPeoplePage();

    await screen.findByText("Moran");
    await user.click(screen.getByRole("button", { name: "Delete" }));

    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Delete Moran" }));

    expect(await within(dialog).findByText("could not delete the person")).toBeInTheDocument();
    expect(screen.getByText("Moran")).toBeInTheDocument();
    expect(within(dialog).getByText("Delete Moran?")).toBeInTheDocument();
  });

  it("renders latest faceprints and seat/microphone lists in the detail panel", async () => {
    const user = userEvent.setup();
    servePeopleApi({
      people: [makePerson()],
      detail: makePersonDetail({
        voiceprints: [makeVoiceprint({ model: "voice-v1", quality: 0.9 })],
        faceprints: [makeFaceprint({ model: "face-v2", quality: 0.82 })],
        seats: [{ camera_key: "cam-main", cx: 0.4, cy: 0.6, confidence: 0.95 }],
        mics: [{ track_title: "Host mic", gain_db: -2 }],
      }),
    });
    renderPeoplePage();

    await screen.findByText("Moran");
    await user.click(screen.getByRole("button", { name: /Moran/ }));

    // Section presence only: headings and their representative rows render.
    expect(await screen.findByText("Latest faceprints")).toBeInTheDocument();
    expect(screen.getByText(/face-v2/)).toBeInTheDocument();
    expect(screen.getByText("Latest voiceprints")).toBeInTheDocument();
    expect(screen.getByText(/voice-v1/)).toBeInTheDocument();
    expect(screen.getByText("cam-main")).toBeInTheDocument();
    expect(screen.getByText("Host mic")).toBeInTheDocument();
  });

  it("shows aliases legibly and seat confidence as text with a meter", async () => {
    const user = userEvent.setup();
    servePeopleApi({
      people: [makePerson({ aliases: ["Mo", "Levy"] })],
      detail: makePersonDetail({
        seats: [{ camera_key: "cam-main", cx: 0.4, cy: 0.6, confidence: 0.95 }],
      }),
    });
    renderPeoplePage();

    expect(await screen.findByText(/Also known as Mo, Levy/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Moran/ }));
    expect(await screen.findByText(/95% · High confidence/)).toBeInTheDocument();
    expect(screen.getByRole("meter", { name: /Seat confidence for cam-main/ })).toBeInTheDocument();
  });
});
