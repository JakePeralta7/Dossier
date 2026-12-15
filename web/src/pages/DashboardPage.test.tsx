import { screen } from "@testing-library/react";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { Job } from "../api/types";
import { makeEpisode, makeJob, makeShow } from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { DashboardPage } from "./DashboardPage";

function serveDashboard({
  readyStatus = 200,
  readyBody = {
    status: "ok",
    checks: { database: "ok", valkey: "ok" },
  },
  jobs = [] as Job[],
}: {
  readyStatus?: number;
  readyBody?: Record<string, unknown>;
  jobs?: Job[];
} = {}) {
  const show = makeShow();
  const episode = makeEpisode();
  server.use(
    http.get("/readyz", () => HttpResponse.json(readyBody, { status: readyStatus })),
    http.get("/api/shows", () =>
      HttpResponse.json({ items: [show], total: 1, limit: 100, offset: 0 }),
    ),
    http.get("/api/shows/:showId/episodes", () =>
      HttpResponse.json({ items: [episode], total: 1, limit: 5, offset: 0 }),
    ),
    http.get("/api/people", () => HttpResponse.json({ items: [], total: 0, limit: 1, offset: 0 })),
    http.get("/api/jobs", () =>
      HttpResponse.json({ items: jobs, total: jobs.length, limit: 6, offset: 0 }),
    ),
  );
}

function renderDashboard() {
  return render(
    <MemoryRouter initialEntries={["/"]}>
      <ReactRouterUiProvider>
        <DashboardPage />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe("DashboardPage health strip", () => {
  it("shows no health line when every check is ok", async () => {
    serveDashboard();
    renderDashboard();

    expect(await screen.findByText("Pilot")).toBeVisible();
    expect(screen.queryByText(/database ok|queue ok|API ok/)).not.toBeInTheDocument();
    expect(screen.queryByText(/unavailable/)).not.toBeInTheDocument();
  });

  it("names the failing check in a plain sentence when readiness is degraded", async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: {
        status: "degraded",
        checks: { database: "ok", valkey: "unavailable" },
      },
    });
    renderDashboard();

    const line = await screen.findByText(/job queue is unavailable/i);
    expect(line).toBeVisible();
    expect(screen.queryByText(/API degraded/)).not.toBeInTheDocument();
    expect(await screen.findByText("Pilot")).toBeVisible();
  });

  it("names both degraded checks when both fail", async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: {
        status: "degraded",
        checks: { database: "unavailable", valkey: "not_configured" },
      },
    });
    renderDashboard();

    const line = await screen.findByText(/database/);
    expect(line).toBeVisible();
    expect(line.textContent).toMatch(/unavailable/);
    expect(line.textContent).toMatch(/job queue/);
    expect(line.textContent).toMatch(/not configured/);
  });

  it("never shows a running job backend message but maps a failed one", async () => {
    serveDashboard({
      jobs: [
        makeJob({
          id: "job-running",
          status: "running",
          progress: 0.5,
          message: "track embedding model mismatch",
        }),
        makeJob({
          id: "job-failed",
          kind: "embed_faces",
          status: "failed",
          progress: 0.5,
          message: "track embedding model mismatch",
        }),
      ],
    });
    renderDashboard();

    expect(await screen.findByText("Embed faces")).toBeVisible();
    // The failed job's raw backend detail is mapped to operator wording
    // (exact sentence owned by errors.test.ts); the running job adds none.
    expect(await screen.findByText(/different model|matched/i)).toBeVisible();
    expect(screen.queryByText("track embedding model mismatch")).not.toBeInTheDocument();
    expect(screen.getAllByText(/different model|matched/i)).toHaveLength(1);
  });

  it("shows service status unavailable without breaking dashboard data", async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: { setup_complete: false },
    });
    renderDashboard();

    expect(await screen.findByText("Service status unavailable.")).toBeVisible();
    // Dashboard data still loads independently of the health fetch.
    expect(await screen.findByText("Pilot")).toBeVisible();
    expect(screen.getByText(/Late Night/)).toBeVisible();
  });
});
