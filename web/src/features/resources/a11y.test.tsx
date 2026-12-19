import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it } from "vitest";
import { makeResource, SHOW_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { serveResourcesApi } from "../../test/resources-api";
import { ResourcesPanel } from "./ResourcesPanel";

describe("resources axe", () => {
  it("finds no serious or critical violations with a catalog and the upload dialog open", async () => {
    const user = userEvent.setup();
    serveResourcesApi({
      resources: [
        makeResource({
          id: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
          name: "Brand Serif",
          metadata: { family: "Brand Serif", subfamily: "Bold" },
        }),
        makeResource({
          id: "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
          name: "Logo",
          kind: "brand",
          filename: "logo.png",
          mime: "image/png",
        }),
        makeResource({
          id: "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
          name: "Boom",
          kind: "sfx",
          filename: "boom.wav",
          mime: "audio/wav",
        }),
      ],
    });
    render(<ResourcesPanel showId={SHOW_ID} />);
    await screen.findByText("Brand Serif");

    await user.click(screen.getByRole("button", { name: "Add resource" }));
    await screen.findByRole("dialog", { name: "Add resource" });

    await expectNoSeriousAxeViolations(document.body);
  });
});
