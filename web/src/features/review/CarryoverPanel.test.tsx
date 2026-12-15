import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeCarryoverPreview, makePerson, PERSON_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { CarryoverPanel } from "./CarryoverPanel";

const DANA_ID = "55555555-5555-4555-8555-555555555555";

function renderPanel() {
  const onConfirm = vi.fn();
  const preview = makeCarryoverPreview({
    rows: [
      {
        cluster: "mic:host",
        mic_key: "host",
        stream_index: 1,
        container: "ep11_all.mov",
        proposed_person_id: PERSON_ID,
        proposed_person_name: "Moran",
        template_person_id: PERSON_ID,
        template_person_name: "Moran",
        title_person_id: PERSON_ID,
        title_person_name: "Moran",
        tier: "agree",
        reason: "Template episode and mic title agree on this semantic mic key.",
        precheckable: true,
        turn_count: 12,
        duration_s: 600,
        template_episode_id: previewTemplateId(),
      },
      {
        cluster: "mic:guest",
        mic_key: "guest",
        stream_index: 2,
        container: "ep11_all.mov",
        proposed_person_id: DANA_ID,
        proposed_person_name: "Dana",
        template_person_id: DANA_ID,
        template_person_name: "Dana",
        title_person_id: PERSON_ID,
        title_person_name: "Moran",
        tier: "conflict",
        reason: "Template names Dana but the mic title names Moran.",
        precheckable: false,
        turn_count: 3,
        duration_s: 45,
        template_episode_id: previewTemplateId(),
      },
      {
        cluster: "mic:audio2",
        mic_key: "audio2",
        stream_index: 4,
        container: "ep11_all.mov",
        proposed_person_id: DANA_ID,
        proposed_person_name: "Dana",
        template_person_id: DANA_ID,
        template_person_name: "Dana",
        title_person_id: null,
        title_person_name: null,
        tier: "slot_only",
        reason: "Generic mic key: this follows the audio slot, not a stable mic name.",
        precheckable: false,
        turn_count: 9,
        duration_s: 120,
        template_episode_id: previewTemplateId(),
      },
    ],
  });
  render(
    <CarryoverPanel
      preview={preview}
      people={[makePerson(), makePerson({ id: DANA_ID, name: "Dana", role: "guest" })]}
      saving={false}
      error={null}
      onConfirm={onConfirm}
    />,
  );
  return { onConfirm };
}

function previewTemplateId(): string {
  return "12121212-1212-4121-8121-121212121212";
}

describe("CarryoverPanel", () => {
  it("renders tiers, pre-checks only agree rows, and attestation gates confirm", async () => {
    const user = userEvent.setup();
    const { onConfirm } = renderPanel();

    expect(screen.getByText(/Carry over mic mapping from Episode 10/)).toBeInTheDocument();
    expect(screen.getByText("Template and title agree")).toBeInTheDocument();
    expect(screen.getByText("Conflict")).toBeInTheDocument();
    expect(screen.getByText("Slot only")).toBeInTheDocument();
    expect(
      screen.getByText(/Template names Dana but the mic title names Moran/),
    ).toBeInTheDocument();
    expect(screen.getByText(/12 turns/)).toBeInTheDocument();
    expect(
      screen.getByText(/Face assignment and voiceprint enrolment stay per-episode flows/),
    ).toBeInTheDocument();

    expect(screen.getByRole("checkbox", { name: /Include host mic/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Include guest mic/ })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Include audio2 mic/ })).not.toBeChecked();

    const confirm = screen.getByRole("button", { name: "Confirm selected mappings" });
    expect(confirm).toBeDisabled();

    await user.click(
      screen.getByRole("checkbox", { name: /Same cast and mic seating as Episode 10/ }),
    );
    expect(confirm).toBeEnabled();

    await user.click(confirm);
    expect(onConfirm).toHaveBeenCalledWith([{ cluster: "mic:host", person_id: PERSON_ID }]);
  });

  it("disables confirm when no row stays selected", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByRole("checkbox", { name: /Include host mic/ }));
    await user.click(
      screen.getByRole("checkbox", { name: /Same cast and mic seating as Episode 10/ }),
    );
    expect(screen.getByRole("button", { name: "Confirm selected mappings" })).toBeDisabled();
  });

  it("posts an overridden person for a row the operator ticks", async () => {
    const user = userEvent.setup();
    const { onConfirm } = renderPanel();

    // Drop the pre-checked agree row, tick the conflict row, and override
    // its proposed template person (Dana) with the title person (Moran).
    await user.click(screen.getByRole("checkbox", { name: /Include host mic/ }));
    await user.click(screen.getByRole("checkbox", { name: /Include guest mic/ }));
    await user.click(screen.getByRole("button", { name: "Person for guest mic" }));
    const list = screen.getByRole("listbox", { name: "Person for guest mic" });
    await user.click(within(list).getByRole("option", { name: /Moran/ }));
    await user.click(
      screen.getByRole("checkbox", { name: /Same cast and mic seating as Episode 10/ }),
    );

    await user.click(screen.getByRole("button", { name: "Confirm selected mappings" }));
    expect(onConfirm).toHaveBeenCalledWith([{ cluster: "mic:guest", person_id: PERSON_ID }]);
  });
});
