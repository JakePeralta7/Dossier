import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { MemoryRouter } from "react-router-dom";
import { toast } from "sonner";
import { describe, expect, it, vi } from "vitest";
import type { Job } from "../api/types";
import { EPISODE_ID, makeJob } from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { JobsPage } from "./JobsPage";

const OTHER_EPISODE_ID = "55555555-5555-4555-8555-555555555555";
const STARTED_AT = "2026-01-01T00:01:00Z";
const FINISHED_AT = "2026-01-01T00:02:00Z";

interface JobsApiState {
  jobs: Job[];
  listRequests: Array<{
    episodeId: string | null;
    status: string | null;
    limit: number;
    offset: number;
  }>;
  cancels: string[];
}

function serveJobsApi(jobs: Job[]): JobsApiState {
  const state: JobsApiState = {
    jobs: jobs.map((job) => ({ ...job })),
    listRequests: [],
    cancels: [],
  };

  server.use(
    http.get("/api/jobs", ({ request }) => {
      const params = new URL(request.url).searchParams;
      const episodeId = params.get("episode_id");
      const status = params.get("status");
      const limit = Number(params.get("limit") ?? "100");
      const offset = Number(params.get("offset") ?? "0");
      state.listRequests.push({ episodeId, status, limit, offset });
      const filtered = state.jobs.filter(
        (job) => (!episodeId || job.episode_id === episodeId) && (!status || job.status === status),
      );
      const items = filtered.slice(offset, offset + limit);
      return HttpResponse.json({
        items,
        total: filtered.length,
        limit,
        offset,
      });
    }),
    http.post("/api/jobs/:jobId/cancel", ({ params }) => {
      const jobId = String(params.jobId);
      state.cancels.push(jobId);
      const job = state.jobs.find((item) => item.id === jobId);
      if (!job) {
        return HttpResponse.json({ detail: "job not found" }, { status: 404 });
      }
      job.status = "cancelled";
      return HttpResponse.json(job);
    }),
  );
  return state;
}

function renderJobsPage() {
  return render(
    <MemoryRouter initialEntries={["/jobs"]}>
      <JobsPage />
    </MemoryRouter>,
  );
}

describe("JobsPage episode filter", () => {
  it("applies the episode ID on Enter, combines it with the status chip, and clears it", async () => {
    const user = userEvent.setup();
    const state = serveJobsApi([
      makeJob({ id: "job-queued", kind: "detect_faces", status: "queued", episode_id: EPISODE_ID }),
      makeJob({
        id: "job-done",
        kind: "analyze_episode",
        status: "succeeded",
        episode_id: EPISODE_ID,
      }),
      makeJob({
        id: "job-other",
        kind: "diarize_episode",
        status: "queued",
        episode_id: OTHER_EPISODE_ID,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();
    expect(screen.getByText("Analyze episode")).toBeInTheDocument();
    expect(screen.getByText("Diarize episode")).toBeInTheDocument();

    const input = screen.getByLabelText("Episode");
    await user.type(input, `${EPISODE_ID}{Enter}`);

    await waitFor(() => {
      expect(state.listRequests.at(-1)).toEqual({
        episodeId: EPISODE_ID,
        status: null,
        limit: 100,
        offset: 0,
      });
    });
    expect(screen.getByText("Detect faces")).toBeInTheDocument();
    expect(screen.queryByText("Diarize episode")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toEqual({
        episodeId: EPISODE_ID,
        status: "succeeded",
        limit: 100,
        offset: 0,
      });
    });
    expect(await screen.findByText("Analyze episode")).toBeInTheDocument();
    expect(screen.queryByText("Detect faces")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect((input as HTMLInputElement).value).toBe("");
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toEqual({
        episodeId: null,
        status: "succeeded",
        limit: 100,
        offset: 0,
      });
    });
  });

  it("rejects a non-UUID episode ID with an inline hint and does not apply it", async () => {
    const user = userEvent.setup();
    const state = serveJobsApi([
      makeJob({ id: "job-1", kind: "detect_faces", status: "queued", episode_id: EPISODE_ID }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Episode"), "not-a-uuid");
    await user.click(screen.getByRole("button", { name: "Filter" }));

    expect(await screen.findByText("Enter a valid episode ID.")).toBeInTheDocument();
    expect(state.listRequests.some((call) => call.episodeId === "not-a-uuid")).toBe(false);
    expect(screen.getByText("Detect faces")).toBeInTheDocument();
  });
});

describe("JobsPage row expansion", () => {
  it("renders times on row click and collapses on a second click", async () => {
    const user = userEvent.setup();
    serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "detect_faces",
        status: "succeeded",
        progress: 1,
        episode_id: EPISODE_ID,
        params: { dataset_dir: "shows/s/ep1", threshold: 0.7 },
        created_at: "2026-01-01T00:00:00Z",
        started_at: STARTED_AT,
        finished_at: FINISHED_AT,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Started:/)).not.toBeInTheDocument();

    await user.click(screen.getByText("Detect faces"));

    // No-raw-params behaviour is owned by the keeper test below.
    expect(screen.getByText(/Started:/).textContent).toContain(
      new Date(STARTED_AT).toLocaleString(),
    );
    expect(screen.getByText(/Finished:/).textContent).toContain(
      new Date(FINISHED_AT).toLocaleString(),
    );
    const episodeLinks = screen.getAllByRole("link", { name: "Open episode" });
    expect(episodeLinks.length).toBeGreaterThan(0);
    for (const episodeLink of episodeLinks) {
      expect(episodeLink).toHaveAttribute("href", `/episodes/${EPISODE_ID}`);
    }
    expect(screen.queryByRole("link", { name: EPISODE_ID })).not.toBeInTheDocument();

    await user.click(screen.getByText("Detect faces"));
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Started:/)).not.toBeInTheDocument();
  });

  it("expands and collapses from the keyboard via the disclosure button", async () => {
    const user = userEvent.setup();
    serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "detect_faces",
        status: "succeeded",
        progress: 1,
        episode_id: EPISODE_ID,
        params: { dataset_dir: "shows/s/ep1" },
        started_at: STARTED_AT,
        finished_at: FINISHED_AT,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();

    const disclosure = screen.getByRole("button", { name: /Detect faces/ });
    expect(disclosure).toHaveAttribute("aria-expanded", "false");
    expect(disclosure).toHaveAttribute(
      "aria-label",
      `Detect faces, created ${new Date("2026-01-01T00:00:00Z").toLocaleString()}`,
    );
    // Collapsed: the detail node is absent, so aria-controls must be omitted.
    expect(disclosure).not.toHaveAttribute("aria-controls");
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();

    disclosure.focus();
    expect(disclosure).toHaveFocus();
    await user.keyboard("{Enter}");

    const expandedDisclosure = screen.getByRole("button", { name: /Detect faces/ });
    expect(expandedDisclosure).toHaveAttribute("aria-expanded", "true");
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
    expect(screen.getByText(/Started:/)).toBeInTheDocument();
    const detail = document.getElementById("job-detail-job-1");
    expect(detail).toBeInTheDocument();
    expect(expandedDisclosure).toHaveAttribute("aria-controls", detail?.id);

    await user.keyboard(" ");
    expect(screen.getByRole("button", { name: /Detect faces/ })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
  });

  it("shows a dash for missing started/finished times", async () => {
    const user = userEvent.setup();
    serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "diarize_episode",
        status: "queued",
        episode_id: null,
        params: {},
        started_at: null,
        finished_at: null,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Diarize episode")).toBeInTheDocument();

    await user.click(screen.getByText("Diarize episode"));

    expect(screen.getByText(/Started:/).textContent).toContain("—");
    expect(screen.getByText(/Finished:/).textContent).toContain("—");
    expect(screen.queryByRole("link", { name: /episode/i })).not.toBeInTheDocument();
  });

  it("never renders raw params in the expanded detail", async () => {
    const user = userEvent.setup();
    const longValue = "x".repeat(5000);
    serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "analyze_episode",
        status: "succeeded",
        params: { blob: longValue, dataset_dir: "shows/s/ep1", threshold: 0.7 },
      }),
    ]);
    const { container } = renderJobsPage();
    expect(await screen.findByText("Analyze episode")).toBeInTheDocument();
    expect(container.querySelector("pre")).toBeNull();

    await user.click(screen.getByText("Analyze episode"));

    expect(container.querySelector("pre")).toBeNull();
    expect(container.textContent).not.toContain(longValue);
    // Raw param keys/values never leak into the detail (merged from the
    // row-expansion test, which keeps only the times/collapse behaviour).
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
    expect(screen.queryByText(/threshold/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Params/)).not.toBeInTheDocument();
  });
});

describe("JobsPage job message", () => {
  it("shows the operator-mapped message only for a failed job, once expanded", async () => {
    const user = userEvent.setup();
    serveJobsApi([
      makeJob({
        id: "job-failed",
        kind: "embed_faces",
        status: "failed",
        progress: 0.5,
        message: "track without embedding",
      }),
      makeJob({
        id: "job-running",
        kind: "detect_faces",
        status: "running",
        progress: 0.5,
        message: "track without embedding",
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Embed faces")).toBeInTheDocument();

    // Collapsed: the failed message is not rendered yet. (Exact mapped
    // sentence owned by errors.test.ts; here only the category is pinned.)
    expect(screen.queryByText(/no face data/i)).not.toBeInTheDocument();

    await user.click(screen.getByText("Embed faces"));
    expect(await screen.findByText(/no face data/i)).toBeInTheDocument();
    expect(screen.queryByText("track without embedding")).not.toBeInTheDocument();

    // A running job never surfaces its backend message, even expanded
    // (expanding it also collapses the failed row above).
    await user.click(screen.getByText("Detect faces"));
    expect(screen.queryByText("track without embedding")).not.toBeInTheDocument();
    expect(screen.queryByText(/no face data/i)).not.toBeInTheDocument();
  });
});

describe("JobsPage cancel action", () => {
  it("still cancels an active job and does not toggle the row expansion", async () => {
    const user = userEvent.setup();
    const state = serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "detect_faces",
        status: "queued",
        progress: 0.5,
        episode_id: EPISODE_ID,
        params: { dataset_dir: "shows/s/ep1" },
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(state.cancels).toEqual(["job-1"]));
    // The filter chip and the job badge both read Cancelled once it lands.
    await waitFor(() => expect(screen.getAllByText("Cancelled").length).toBeGreaterThanOrEqual(2));
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
    // Clicking Cancel must not have expanded the row.
    expect(screen.queryByText(/dataset_dir/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Started:/)).not.toBeInTheDocument();
  });
});

describe("JobsPage analysis chain labels", () => {
  it("labels the split ASD stage kinds", async () => {
    serveJobsApi([
      makeJob({
        id: "job-program",
        kind: "detect_asd_program",
        status: "running",
        progress: 0.5,
        episode_id: EPISODE_ID,
      }),
      makeJob({
        id: "job-others",
        kind: "detect_asd_others",
        status: "succeeded",
        progress: 1,
        episode_id: EPISODE_ID,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Detect active speaker (program)")).toBeInTheDocument();
    expect(screen.getByText("Detect active speaker (others)")).toBeInTheDocument();
  });
});

describe("JobsPage touch targets", () => {
  it("applies the touch-target utility to filter, toggle and Cancel", async () => {
    serveJobsApi([makeJob({ status: "running" })]);
    renderJobsPage();

    const filter = await screen.findByRole("button", { name: "Running" });
    expect(filter).toHaveClass("touch-target");
    expect(await screen.findByRole("button", { name: /created/ })).toHaveClass("touch-target");
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveClass("touch-target");
  });
});

describe("JobsPage legibility", () => {
  it("shows duration in the expanded detail from started/finished", async () => {
    const user = userEvent.setup();
    serveJobsApi([
      makeJob({
        id: "job-1",
        kind: "detect_faces",
        status: "succeeded",
        progress: 1,
        started_at: STARTED_AT,
        finished_at: FINISHED_AT,
      }),
    ]);
    renderJobsPage();
    await user.click(await screen.findByText("Detect faces"));
    expect(screen.getByText(/Duration: 1:00/)).toBeInTheDocument();
  });

  it("humanizes an unknown kind and renders indeterminate progress", async () => {
    serveJobsApi([
      makeJob({
        id: "job-mystery",
        kind: "mystery_kind",
        status: "running",
        progress: Number.NaN,
      }),
    ]);
    renderJobsPage();
    expect(await screen.findByText("Mystery kind")).toBeInTheDocument();
    expect(screen.getByText("Progress unknown")).toBeInTheDocument();
    const bar = screen.getByRole("progressbar", { name: "Mystery kind progress" });
    expect(bar).not.toHaveAttribute("aria-valuenow");
  });

  it("offers a clear-filters empty state when a status filter matches nothing", async () => {
    const user = userEvent.setup();
    serveJobsApi([makeJob({ id: "job-1", kind: "detect_faces", status: "succeeded" })]);
    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Failed" }));
    expect(await screen.findByText("No jobs match these filters")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();
  });
});

describe("JobsPage pagination", () => {
  it("loads more jobs with offset while preserving filters and total count", async () => {
    const user = userEvent.setup();
    const jobs = Array.from({ length: 101 }, (_, index) =>
      makeJob({
        id: `job-${index + 1}`,
        kind: "detect_faces",
        status: index === 0 ? "failed" : "succeeded",
        episode_id: EPISODE_ID,
        created_at: `2026-01-01T00:${String(index % 60).padStart(2, "0")}:00Z`,
      }),
    );
    const state = serveJobsApi(jobs);
    renderJobsPage();

    expect((await screen.findAllByText("Detect faces")).length).toBe(100);
    expect(screen.getByText(/Showing 1–100 of 101/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Load more" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: "Failed" }));
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toEqual({
        episodeId: null,
        status: "failed",
        limit: 100,
        offset: 0,
      });
    });
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "All" }));
    expect(await screen.findByText(/Showing 1–100 of 101/)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Load more" })).toBeEnabled();

    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toEqual({
        episodeId: null,
        status: null,
        limit: 100,
        offset: 100,
      });
    });
    expect(await screen.findByText(/Showing 101–101 of 101/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Load more" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Previous" })).toBeEnabled();

    await user.click(screen.getByRole("button", { name: "Previous" }));
    expect(await screen.findByText(/Showing 1–100 of 101/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Load more" })).toBeEnabled();
  });

  it("resets offset in filter handlers without a stale-offset request", async () => {
    const user = userEvent.setup();
    const jobs = Array.from({ length: 101 }, (_, index) =>
      makeJob({
        id: `job-${index + 1}`,
        kind: "detect_faces",
        status: "succeeded",
        episode_id: EPISODE_ID,
      }),
    );
    const state = serveJobsApi(jobs);
    renderJobsPage();

    expect((await screen.findAllByText("Detect faces")).length).toBe(100);
    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toMatchObject({ status: null, offset: 100 });
    });

    await user.click(screen.getByRole("button", { name: "Failed" }));
    await waitFor(() => {
      expect(state.listRequests.at(-1)).toMatchObject({ status: "failed", offset: 0 });
    });
    expect(state.listRequests.some((r) => r.status === "failed" && r.offset === 100)).toBe(false);
  });

  it("clamps offset back to first page when a settled response is past the end", async () => {
    const user = userEvent.setup();
    server.use(
      http.get("/api/jobs", ({ request }) => {
        const params = new URL(request.url).searchParams;
        const offset = Number(params.get("offset") ?? "0");
        const limit = Number(params.get("limit") ?? "100");
        if (offset > 0) {
          return HttpResponse.json({ items: [], total: 101, limit, offset });
        }
        const items = Array.from({ length: 100 }, (_, index) =>
          makeJob({
            id: `job-${index + 1}`,
            kind: "detect_faces",
            status: "succeeded",
            episode_id: EPISODE_ID,
            created_at: `2026-01-01T00:${String(index % 60).padStart(2, "0")}:00Z`,
          }),
        );
        return HttpResponse.json({ items, total: 101, limit, offset });
      }),
    );
    renderJobsPage();

    expect((await screen.findAllByText("Detect faces")).length).toBe(100);
    await user.click(screen.getByRole("button", { name: "Load more" }));

    await waitFor(() => {
      expect(screen.getByText(/Showing 1–100 of 101/)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
  });
});

describe("JobsPage cancel failure", () => {
  it("shows actionable feedback when cancel fails", async () => {
    const user = userEvent.setup();
    const toastError = vi.spyOn(toast, "error").mockImplementation(() => "toast-1");
    server.use(
      http.get("/api/jobs", () =>
        HttpResponse.json({
          items: [makeJob({ id: "job-1", kind: "detect_faces", status: "running" })],
          total: 1,
          limit: 100,
          offset: 0,
        }),
      ),
      http.post("/api/jobs/:jobId/cancel", () =>
        HttpResponse.json(
          { detail: "Cannot cancel a succeeded job", code: "conflict" },
          { status: 409 },
        ),
      ),
    );

    renderJobsPage();
    expect(await screen.findByText("Detect faces")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(toastError).toHaveBeenCalled());
    expect(String(toastError.mock.calls[0]?.[0])).toMatch(
      /could not cancel|cannot cancel|try again/i,
    );
    toastError.mockRestore();
  });
});
