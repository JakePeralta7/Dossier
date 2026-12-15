import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { MappingPage } from "../../pages/MappingPage";
import { expectNoSeriousAxeViolations } from "../../test/axe";
import {
  EPISODE_ID,
  makeFaceCluster,
  makeIdentitySuggestions,
  makePerson,
  makeSubject,
  makeTurn,
  SHOW_ID,
} from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { CLEARED_MATCH, serveReviewApi } from "../../test/review-api";
import { FaceClusterMergeDialog } from "./FaceClusterSheet";
import { IdentityPanel } from "./IdentityPanel";
import { MergeDialog } from "./MergeDialog";
import { SplitDialog } from "./SplitDialog";

async function renderReviewShell() {
  serveReviewApi({
    matches: [CLEARED_MATCH],
    turns: [
      makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
      makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 }),
    ],
    suggestions: makeIdentitySuggestions(),
  });
  render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/mapping`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id/mapping" element={<MappingPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
  await screen.findByRole("heading", { name: "Identity review" });
  await screen.findByRole("listbox", { name: "Subject queue" });
  await within(screen.getByRole("listbox", { name: "Subject queue" })).findByRole("option", {
    name: /SUBJECT 01/,
  });
}

const subjects = [
  makeSubject({
    cluster: "a",
    code: "SUBJECT 01",
    personName: "Moran",
    faceTrackId: "44444444-4444-4444-8444-444444444444",
  }),
  makeSubject({
    cluster: "b",
    code: "SUBJECT 02",
    turnCount: 2,
  }),
];

describe("axe", () => {
  it("finds no serious or critical violations on the review shell", async () => {
    await renderReviewShell();
    await expectNoSeriousAxeViolations(document.body);
  });

  it("finds none in the merge dialog", async () => {
    render(
      <MergeDialog
        open
        episodeId={EPISODE_ID}
        subjects={subjects}
        currentCluster="a"
        onOpenChange={() => {}}
        onMerged={() => {}}
      />,
    );
    const dialog = await screen.findByRole("dialog");
    await expectNoSeriousAxeViolations(dialog);
  });

  it("finds none in the split dialog", async () => {
    render(
      <SplitDialog
        open
        episodeId={EPISODE_ID}
        subject={makeSubject({
          cluster: "SPEAKER_00",
          code: "SUBJECT 01",
          turns: [
            makeTurn({
              id: "turn-a",
              cluster: "SPEAKER_00",
              start_s: 0,
              end_s: 10,
            }),
            makeTurn({
              id: "turn-b",
              cluster: "SPEAKER_00",
              start_s: 65,
              end_s: 75,
            }),
          ],
        })}
        onOpenChange={() => {}}
        onSplit={() => {}}
      />,
    );
    const dialog = await screen.findByRole("dialog", {
      name: "Split subject…",
    });
    expect(screen.getByRole("checkbox", { name: "Turn 1: 0:00–0:10 · 10s" })).toBeInTheDocument();
    await expectNoSeriousAxeViolations(dialog);
  });

  it("finds none in the create-person dialog", async () => {
    const user = userEvent.setup();
    render(
      <IdentityPanel
        subject={subjects[0]}
        draft={{ personId: "", faceTrackId: "" }}
        dirty={false}
        people={[makePerson()]}
        showId={SHOW_ID}
        suggestions={null}
        suggestionsUnavailable={false}
        suggestionsDismissed={false}
        onPersonChange={() => {}}
        onPeopleChange={() => {}}
        onDismiss={() => {}}
        onOpenMerge={() => {}}
        onOpenSplit={() => {}}
      />,
    );
    await user.click(screen.getByRole("button", { name: /Create person/ }));
    const dialog = await screen.findByRole("dialog", { name: "Create person" });
    expect(dialog).toBeInTheDocument();
    await expectNoSeriousAxeViolations(dialog);
  });
});

describe("merge dialog radio semantics", () => {
  it("gives MergeDialog one tab stop and arrow-key selection", async () => {
    const user = userEvent.setup();
    render(
      <MergeDialog
        open
        episodeId={EPISODE_ID}
        subjects={[...subjects, makeSubject({ cluster: "c", code: "SUBJECT 03", turnCount: 3 })]}
        currentCluster="a"
        onOpenChange={() => {}}
        onMerged={() => {}}
      />,
    );
    const dialog = await screen.findByRole("dialog");
    const radios = within(dialog).getAllByRole("radio");
    expect(radios).toHaveLength(2);
    // Native radio group: exactly one tab stop for the whole group.
    expect(radios.filter((radio) => radio.tabIndex === 0)).toHaveLength(1);
    expect(radios[0]).not.toBeChecked();
    expect(radios[1]).not.toBeChecked();

    radios[0].focus();
    expect(document.activeElement).toBe(radios[0]);

    // Tabbing away from the group skips the other radio entirely, and
    // shift-tab returns to the group's single tab stop.
    await user.tab();
    expect(document.activeElement).toBe(within(dialog).getByRole("button", { name: "Cancel" }));
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(radios[0]);

    await user.keyboard("{ArrowDown}");
    expect(radios[1]).toBeChecked();
    expect(document.activeElement).toBe(radios[1]);

    await user.keyboard("{ArrowUp}");
    expect(radios[0]).toBeChecked();
    expect(document.activeElement).toBe(radios[0]);

    // Space selects the focused radio.
    radios[1].focus();
    await user.keyboard(" ");
    expect(radios[1]).toBeChecked();
    expect(within(dialog).getByRole("button", { name: /Merge into SUBJECT 03/ })).toBeEnabled();
  });

  it("gives FaceClusterMergeDialog one tab stop and arrow-key selection", async () => {
    const user = userEvent.setup();
    render(
      <FaceClusterMergeDialog
        open
        episodeId={EPISODE_ID}
        clusters={[
          makeFaceCluster({ key: "fc1" }),
          makeFaceCluster({ key: "fc2", person_name: "Moran" }),
          makeFaceCluster({ key: "fc3" }),
        ]}
        currentKey="fc1"
        onOpenChange={() => {}}
        onMerged={() => {}}
      />,
    );
    const dialog = await screen.findByRole("dialog");
    const radios = within(dialog).getAllByRole("radio");
    expect(radios).toHaveLength(2);
    expect(radios.filter((radio) => radio.tabIndex === 0)).toHaveLength(1);

    radios[0].focus();
    await user.keyboard("{ArrowDown}");
    expect(radios[1]).toBeChecked();
    expect(document.activeElement).toBe(radios[1]);

    await user.keyboard("{ArrowUp}");
    expect(radios[0]).toBeChecked();
    expect(document.activeElement).toBe(radios[0]);
  });
});
