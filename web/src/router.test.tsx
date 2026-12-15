import { screen } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api/client";
import { AppRoutes } from "./router";
import { EPISODE_ID } from "./test/fixtures";
import { renderWithQuery as render } from "./test/query";

// Simulate a stale-tab chunk-load failure after a redeploy: importing the
// lazy editor module rejects instead of resolving.
vi.mock("./features/editor/EditorPage", () => {
  throw new Error("Failed to fetch dynamically imported module");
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

describe("AppRoutes editor route", () => {
  it("renders the ErrorBoundary fallback when the lazy editor chunk fails to load", async () => {
    render(
      <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/editor`]}>
        <ReactRouterUiProvider>
          <AppRoutes />
        </ReactRouterUiProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByRole("heading", { name: /couldn't load this page/i })).toBeVisible();
    expect(screen.getByText(/could not finish loading/i)).toBeVisible();
    expect(screen.getByRole("button", { name: /try again/i })).toBeVisible();
  });
});
