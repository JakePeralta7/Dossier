import { screen } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api/client";
import { routeFeatures } from "./core/features";
import { AppRoutes, EditorLoadingFallback, RouteLoadingFallback } from "./router";
import { EPISODE_ID } from "./test/fixtures";
import { renderWithQuery as render } from "./test/query";

// Same stale-chunk failure as router.test.tsx: importing the lazy editor
// module rejects instead of resolving.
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

describe("RouteLoadingFallback", () => {
  it("shows a status fallback for a lazily loaded shell route", () => {
    const models = routeFeatures.find((feature) => feature.id === "models");
    expect(models).toBeDefined();
    if (!models) return;
    render(<RouteLoadingFallback feature={models} />);
    expect(screen.getByRole("status")).toHaveTextContent(/loading page/i);
  });
});

describe("EditorLoadingFallback", () => {
  it("shows the breadcrumb trail, a skeleton content shape and a loading status", async () => {
    render(
      <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/editor`]}>
        <ReactRouterUiProvider>
          <Routes>
            <Route path="episodes/:id/editor" element={<EditorLoadingFallback />} />
          </Routes>
        </ReactRouterUiProvider>
      </MemoryRouter>,
    );

    expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toBeVisible();
    expect(screen.getByText("Editor")).toBeVisible();
    expect(await screen.findByRole("status")).toHaveTextContent(/opening the editor/i);

    const main = screen.getByRole("main", { name: /editor content/i });
    expect(main).toHaveAttribute("aria-busy", "true");
    const skeleton = main.querySelector('[aria-hidden="true"]');
    expect(skeleton).not.toBeNull();
    expect(skeleton?.querySelector(".animate-pulse")).not.toBeNull();
  });
});

describe("editor route error surface", () => {
  it("offers Try again and a Back to episode escape when the chunk fails", async () => {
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
    expect(screen.getByRole("button", { name: /try again/i })).toHaveClass("touch-target");
    expect(screen.getByRole("button", { name: /back to episode/i })).toBeVisible();
    expect(screen.getByRole("button", { name: /back to episode/i })).toHaveClass("touch-target");
  });
});
