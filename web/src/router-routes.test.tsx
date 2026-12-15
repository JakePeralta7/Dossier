import { screen } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api/client";
import { AppRoutes } from "./router";
import { EPISODE_ID, SHOW_ID } from "./test/fixtures";
import { renderWithQuery as render } from "./test/query";

vi.mock("./pages/DashboardPage", async () => {
  const { createElement } = await import("react");
  return { DashboardPage: () => createElement("h1", null, "Dashboard") };
});
vi.mock("./pages/ShowsPage", async () => {
  const { createElement } = await import("react");
  return { ShowsPage: () => createElement("h1", null, "Shows") };
});
vi.mock("./pages/ShowPage", async () => {
  const { createElement } = await import("react");
  return { ShowPage: () => createElement("h1", null, "Show") };
});
vi.mock("./pages/PeoplePage", async () => {
  const { createElement } = await import("react");
  return { PeoplePage: () => createElement("h1", null, "People") };
});
vi.mock("./pages/EpisodePage", async () => {
  const { createElement } = await import("react");
  return { EpisodePage: () => createElement("h1", null, "Episode") };
});
vi.mock("./pages/MappingPage", async () => {
  const { createElement } = await import("react");
  return { MappingPage: () => createElement("h1", null, "Identity review") };
});
vi.mock("./pages/JobsPage", async () => {
  const { createElement } = await import("react");
  return { JobsPage: () => createElement("h1", null, "Jobs") };
});
vi.mock("./pages/ModelsPage", async () => {
  const { createElement } = await import("react");
  return { ModelsPage: () => createElement("h1", null, "Models") };
});
vi.mock("./pages/SettingsPage", async () => {
  const { createElement } = await import("react");
  return { SettingsPage: () => createElement("h1", null, "Settings") };
});
vi.mock("./features/editor/EditorPage", async () => {
  const { createElement } = await import("react");
  return { EditorPage: () => createElement("h1", null, "Editor") };
});

beforeEach(() => {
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

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <ReactRouterUiProvider>
        <AppRoutes />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

const routes: Array<{ path: string; heading: string; shell: boolean }> = [
  { path: "/", heading: "Dashboard", shell: true },
  { path: "/shows", heading: "Shows", shell: true },
  { path: `/shows/${SHOW_ID}`, heading: "Show", shell: true },
  { path: `/shows/${SHOW_ID}/people`, heading: "People", shell: true },
  { path: `/episodes/${EPISODE_ID}`, heading: "Episode", shell: true },
  { path: `/episodes/${EPISODE_ID}/mapping`, heading: "Identity review", shell: true },
  { path: `/episodes/${EPISODE_ID}/editor`, heading: "Editor", shell: false },
  { path: "/jobs", heading: "Jobs", shell: true },
  { path: "/models", heading: "Models", shell: true },
  { path: "/settings", heading: "Settings", shell: true },
];

describe("AppRoutes generated from route descriptors", () => {
  for (const route of routes) {
    it(`renders ${route.path} lazily inside ${route.shell ? "the app shell" : "no shell"}`, async () => {
      renderAt(route.path);
      expect(await screen.findByRole("heading", { name: route.heading })).toBeVisible();
      const nav = screen.queryByRole("navigation", { name: "Main navigation" });
      if (route.shell) {
        expect(nav).toBeInTheDocument();
      } else {
        expect(nav).not.toBeInTheDocument();
      }
    });
  }

  it("redirects unknown paths to the Dashboard index route", async () => {
    renderAt("/does-not-exist");
    expect(await screen.findByRole("heading", { name: "Dashboard" })).toBeVisible();
  });
});
