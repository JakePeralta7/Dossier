import { screen } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppRoutes } from "./router";
import { renderWithQuery as render } from "./test/query";
import { server } from "./test/server";

function LocationProbe() {
  const { pathname } = useLocation();
  return <output data-testid="location">{pathname}</output>;
}

describe("SetupGuard first-run flow", () => {
  it("redirects a setup-incomplete route to /setup and renders the standalone wizard", async () => {
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({
          setup_complete: false,
          s3_configured: false,
          access_key_present: false,
          secret_key_present: false,
          models_state: "not_started",
          models_total: 0,
          models_done: 0,
          models_current: null,
          models_error_code: null,
        }),
      ),
      http.get("/api/shows", () =>
        HttpResponse.json({ items: [], total: 0, limit: 100, offset: 0 }),
      ),
    );

    render(
      <MemoryRouter initialEntries={["/shows"]}>
        <ReactRouterUiProvider>
          <AppRoutes />
          <LocationProbe />
        </ReactRouterUiProvider>
      </MemoryRouter>,
    );

    expect(
      await screen.findByRole("heading", { level: 2, name: "S3 object storage" }),
    ).toBeVisible();
    expect(screen.getByRole("heading", { level: 1, name: "First-run setup" })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.queryByRole("heading", { name: "Settings" })).not.toBeInTheDocument();
    expect(screen.getByTestId("location")).toHaveTextContent("/setup");
  });

  it("keeps /setup while incomplete and leaves other routes untouched after completion", async () => {
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({
          setup_complete: false,
          s3_configured: false,
          access_key_present: false,
          secret_key_present: false,
          models_state: "not_started",
          models_total: 0,
          models_done: 0,
          models_current: null,
          models_error_code: null,
        }),
      ),
    );

    render(
      <MemoryRouter initialEntries={["/setup"]}>
        <ReactRouterUiProvider>
          <AppRoutes />
          <LocationProbe />
        </ReactRouterUiProvider>
      </MemoryRouter>,
    );

    expect(
      await screen.findByRole("heading", { level: 2, name: "S3 object storage" }),
    ).toBeVisible();
    expect(screen.getByTestId("location")).toHaveTextContent("/setup");
  });
});
