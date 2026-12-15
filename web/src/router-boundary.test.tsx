import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api/client";
import { AppRoutes } from "./router";
import { renderWithQuery as render } from "./test/query";

// A shell route's lazy chunk fails to load (e.g. stale tab after a deploy).
vi.mock("./pages/ModelsPage", () => {
  throw new Error("Failed to fetch dynamically imported module");
});

// Escape destination is a normal lazy route.
vi.mock("./pages/DashboardPage", async () => {
  const { createElement } = await import("react");
  return { DashboardPage: () => createElement("h1", null, "Dashboard") };
});

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(api, "setupStatus").mockResolvedValue({
    setup_complete: true,
    s3_configured: false,
    access_key_present: false,
    secret_key_present: false,
    models_state: "complete",
    models_total: 0,
    models_done: 0,
    models_current: null,
    models_error_code: null,
  });
});

describe("generalized RouteBoundary", () => {
  it("keeps the shell, shows retry + escape, and escapes to the parent route", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/models"]}>
        <ReactRouterUiProvider>
          <AppRoutes />
        </ReactRouterUiProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByRole("heading", { name: /couldn't load this page/i })).toBeVisible();
    expect(screen.getByText(/could not finish loading/i)).toBeVisible();
    expect(screen.getByRole("button", { name: /try again/i })).toHaveClass("touch-target");
    expect(screen.getByRole("button", { name: /try again/i })).toBeVisible();
    expect(screen.getByRole("button", { name: /back to dashboard/i })).toBeVisible();
    expect(screen.getByRole("button", { name: /back to dashboard/i })).toHaveClass("touch-target");
    // The shell and its nav stay usable while the page content is in error.
    expect(screen.getByRole("link", { name: "Shows" })).toBeVisible();

    await user.click(screen.getByRole("button", { name: /back to dashboard/i }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "Dashboard" })).toBeVisible());
  });
});
