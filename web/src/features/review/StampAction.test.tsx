import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { makeSubject, PERSON_ID } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { StampAction, type StampActionProps } from "./StampAction";

function renderStamp(overrides: Partial<StampActionProps> = {}) {
  const props: StampActionProps = {
    subject: makeSubject({ personId: PERSON_ID, personName: "Moran" }),
    draft: { personId: PERSON_ID, faceTrackId: "" },
    dirty: false,
    voiceOnFile: true,
    canEnroll: false,
    faceReady: false,
    saving: false,
    error: null,
    onStamp: vi.fn(),
    onWithdraw: vi.fn(),
    ...overrides,
  };
  render(<StampAction {...props} />);
  return props;
}

describe("StampAction face evidence", () => {
  it("stamps voice without any face evidence, pointing at Face clusters", async () => {
    const user = userEvent.setup();
    const props = renderStamp({ faceReady: false });

    expect(screen.getByText(/Face clusters section/)).toBeInTheDocument();
    const stamp = screen.getByRole("button", { name: "Stamp identity" });
    expect(stamp).toBeEnabled();

    await user.click(stamp);
    expect(props.onStamp).toHaveBeenCalledTimes(1);
  });

  it("reports ready when the draft person carries face evidence", () => {
    renderStamp({
      subject: makeSubject({ personId: PERSON_ID, personName: "Moran", face: true }),
      faceReady: undefined,
    });

    expect(screen.getByText("Face attached to this person.")).toBeInTheDocument();
  });

  it("still requires identity and voice (or enrollable voice)", async () => {
    const user = userEvent.setup();
    const noIdentity = renderStamp({
      draft: { personId: "", faceTrackId: "" },
      faceReady: true,
    });
    expect(screen.getByRole("button", { name: "Stamp identity" })).toBeDisabled();
    expect(screen.getByText(/To stamp: choose a person/)).toBeInTheDocument();
    expect(noIdentity.onStamp).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Stamp identity" }));
    expect(noIdentity.onStamp).not.toHaveBeenCalled();
  });

  it("is disabled with no voice on file and no enrollment path, even with face", () => {
    renderStamp({ voiceOnFile: false, canEnroll: false, faceReady: true });

    expect(screen.getByRole("button", { name: "Stamp identity" })).toBeDisabled();
    expect(screen.getByText("Missing")).toBeInTheDocument();
  });

  it("allows the pending-enrollment voice state without face evidence", () => {
    renderStamp({ voiceOnFile: false, canEnroll: true, faceReady: false });

    expect(screen.getByText("Pending enrollment")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stamp identity" })).toBeEnabled();
  });
});
