import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { screen, within } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, it } from "vitest";
import { EPISODE_ID, makeIdentitySuggestions, makeTurn } from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { CLEARED_MATCH, serveReviewApi } from "../test/review-api";
import { MappingPage } from "./MappingPage";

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

describe("MappingPage axe", () => {
  it("finds no serious or critical violations on the review shell", async () => {
    await renderReviewShell();
    await expectNoSeriousAxeViolations(document.body);
  });
});
