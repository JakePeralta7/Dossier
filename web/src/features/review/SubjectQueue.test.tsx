import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Combobox } from "@ui";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { makeSubject } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { SubjectQueue } from "./SubjectQueue";
import { SHORTCUTS_STORAGE_KEY } from "./shortcuts";

const SUBJECTS = [
  makeSubject({ cluster: "c1", code: "SUBJECT 01" }),
  makeSubject({ cluster: "c2", code: "SUBJECT 02" }),
  makeSubject({ cluster: "c3", code: "SUBJECT 03" }),
];

function Harness() {
  const [selected, setSelected] = useState("c1");
  return <SubjectQueue subjects={SUBJECTS} selectedCluster={selected} onSelect={setSelected} />;
}

function selectedCode(): string | null {
  return (
    screen
      .getAllByRole("option")
      .find((option) => option.getAttribute("aria-selected") === "true")
      ?.textContent?.match(/SUBJECT \d+/)?.[0] ?? null
  );
}

function queue(): HTMLElement {
  return screen.getByRole("listbox", { name: "Subject queue" });
}

beforeEach(() => {
  window.localStorage.clear();
});

describe("SubjectQueue shortcuts", () => {
  it("moves with j/k and arrows, wrapping at both ends, when the queue is focused", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    queue().focus();

    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 02");
    await user.keyboard("{ArrowDown}");
    expect(selectedCode()).toBe("SUBJECT 03");
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 01");
    await user.keyboard("k");
    expect(selectedCode()).toBe("SUBJECT 03");
    await user.keyboard("{ArrowUp}");
    expect(selectedCode()).toBe("SUBJECT 02");
    await user.keyboard("{ArrowLeft}");
    expect(selectedCode()).toBe("SUBJECT 01");
    await user.keyboard("{ArrowRight}");
    expect(selectedCode()).toBe("SUBJECT 02");
  });

  it("does nothing when the queue is not focused", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 01");
  });

  it("does nothing while a dialog is open", async () => {
    const user = userEvent.setup();
    render(
      <>
        <Harness />
        <div role="dialog" data-state="open" aria-label="Merge subjects" />
      </>,
    );
    queue().focus();
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 01");
  });

  it("does nothing while a combobox popup is open", async () => {
    const user = userEvent.setup();
    render(
      <>
        <Harness />
        <Combobox label="Person" options={[{ value: "p1", label: "Moran" }]} />
      </>,
    );
    // Closed searchable combobox trigger is a button (input takes
    // role="combobox" once the popup opens).
    await user.click(screen.getByRole("button", { name: "Person" }));
    // The popup owns the keyboard even if focus is moved back to the queue.
    queue().focus();
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 01");
  });

  it("disables only j/k when shortcuts are off, keeps arrows, and persists", async () => {
    const user = userEvent.setup();
    const { unmount } = render(<Harness />);
    const toggle = screen.getByRole("switch", { name: "Keyboard shortcuts" });
    expect(toggle).toHaveAttribute("aria-checked", "true");

    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(window.localStorage.getItem(SHORTCUTS_STORAGE_KEY)).toBe("off");

    queue().focus();
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 01");
    await user.keyboard("k");
    expect(selectedCode()).toBe("SUBJECT 01");
    // WCAG 2.1.4 covers character shortcuts only: arrows keep navigating.
    await user.keyboard("{ArrowDown}");
    expect(selectedCode()).toBe("SUBJECT 02");
    await user.keyboard("{ArrowLeft}");
    expect(selectedCode()).toBe("SUBJECT 01");

    unmount();
    render(<Harness />);
    expect(screen.getByRole("switch", { name: "Keyboard shortcuts" })).toHaveAttribute(
      "aria-checked",
      "false",
    );
  });

  it("moves with both j/k and arrows again after shortcuts are turned back on", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const toggle = screen.getByRole("switch", { name: "Keyboard shortcuts" });
    await user.click(toggle);
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "true");

    queue().focus();
    await user.keyboard("j");
    expect(selectedCode()).toBe("SUBJECT 02");
    await user.keyboard("k");
    expect(selectedCode()).toBe("SUBJECT 01");
    await user.keyboard("{ArrowDown}");
    expect(selectedCode()).toBe("SUBJECT 02");
    await user.keyboard("{ArrowUp}");
    expect(selectedCode()).toBe("SUBJECT 01");
  });

  it("labels a dedicated-mic subject by its mic key with the code secondary", () => {
    render(
      <SubjectQueue
        subjects={[
          makeSubject({
            cluster: "mic:host",
            code: "SUBJECT 01",
            micKey: "host",
            personName: null,
          }),
          makeSubject({ cluster: "c2", code: "SUBJECT 02" }),
        ]}
        selectedCluster="mic:host"
        onSelect={() => {}}
      />,
    );

    const row = screen.getByRole("option", { name: /HOST/ });
    expect(row).toHaveTextContent("HOST");
    expect(row).toHaveTextContent("SUBJECT 01");
    expect(row).toHaveTextContent("Dedicated mic");
  });

  it("keeps the hint in step with the toggle", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    expect(screen.getByText(/J\/K/)).toBeInTheDocument();
    expect(screen.queryByText(/J\/K off/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("switch", { name: "Keyboard shortcuts" }));
    expect(screen.getByText(/J\/K off/)).toBeInTheDocument();
  });

  it("shows the delayed loading state instead of an empty rail while fetching", () => {
    vi.useFakeTimers();
    try {
      render(<SubjectQueue subjects={[]} selectedCluster={null} onSelect={() => {}} loading />);
      expect(screen.queryByRole("listbox", { name: "Subject queue" })).not.toBeInTheDocument();
      expect(screen.queryByText("Loading subjects…")).not.toBeInTheDocument();
      act(() => vi.advanceTimersByTime(250));
      expect(screen.getByText("Loading subjects…")).toBeInTheDocument();
      expect(screen.queryByRole("listbox", { name: "Subject queue" })).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
