import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { makeEpisode, makeSubject } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { CaseHeader } from "./CaseHeader";

const baseProps = {
  episode: makeEpisode(),
  showName: "Late Night",
  subjects: [makeSubject()],
  clearedCount: 0,
  faceCount: 0,
  voiceCount: 0,
  exporting: false,
  onExport: () => {},
};

describe("CaseHeader export gate", () => {
  it("associates a disabled reason with the export button", () => {
    const reason = "Export blocked: SUBJECT 01 has no person.";
    render(<CaseHeader {...baseProps} disabledReason={reason} />);

    const button = screen.getByRole("button", { name: /Export labels/ });
    expect(button).toBeDisabled();
    const describedBy = button.getAttribute("aria-describedby");
    expect(describedBy).toBeTruthy();
    expect(document.getElementById(describedBy as string)).toHaveTextContent(reason);
  });

  it("leaves the button undescribed when nothing blocks the export", () => {
    render(<CaseHeader {...baseProps} disabledReason={null} />);

    const button = screen.getByRole("button", { name: /Export labels/ });
    expect(button).toBeEnabled();
    expect(button).not.toHaveAttribute("aria-describedby");
  });
});
