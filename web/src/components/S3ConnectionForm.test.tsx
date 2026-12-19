import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { S3ConnectionForm } from "./S3ConnectionForm";

describe("S3ConnectionForm", () => {
  it("shows the shared success message when the probe answers ok", async () => {
    const user = userEvent.setup();
    const probe = vi.fn(async () => ({ ok: true, error_code: null }));
    render(<S3ConnectionForm probe={probe} />);

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(
      await screen.findByText("Connection succeeded: the bucket answered a read-only check."),
    ).toBeVisible();
    expect(probe).toHaveBeenCalledTimes(1);
  });

  it("maps a structured probe failure to operator wording", async () => {
    const user = userEvent.setup();
    render(<S3ConnectionForm probe={async () => ({ ok: false, error_code: "access_denied" })} />);

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(await screen.findByText("The endpoint rejected the credentials.")).toBeVisible();
  });

  it("shows a thrown probe failure locally", async () => {
    const user = userEvent.setup();
    render(
      <S3ConnectionForm
        probe={async () => {
          throw new Error("probe exploded");
        }}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(await screen.findByText("probe exploded")).toBeVisible();
  });

  it("lets the page claim a rejected probe", async () => {
    const user = userEvent.setup();
    const onProbeError = vi.fn(() => true);
    render(
      <S3ConnectionForm
        onProbeError={onProbeError}
        probe={async () => {
          throw new Error("claimed by the page");
        }}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(onProbeError).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("claimed by the page")).not.toBeInTheDocument();
  });

  it("disables the test while the page is busy", () => {
    render(<S3ConnectionForm disabled probe={async () => ({ ok: true, error_code: null })} />);

    expect(screen.getByRole("button", { name: "Test connection" })).toBeDisabled();
  });
});
