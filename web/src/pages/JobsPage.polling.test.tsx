import { act, fireEvent, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { QUERY_KEYS } from "../api/query-keys";
import type { Job, Page } from "../api/types";
import { EPISODE_ID, makeJob } from "../test/fixtures";
import { renderWithQuery as render } from "../test/query";
import { JobsPage } from "./JobsPage";

vi.mock("../api/client", () => ({
  api: {
    listJobs: vi.fn(),
    cancelJob: vi.fn(),
  },
}));

const listJobs = vi.mocked(api.listJobs);

function page(jobs: Job[]): Page<Job> {
  return { items: jobs, total: jobs.length, limit: 100, offset: 0 };
}

function renderJobsPage() {
  return render(
    <MemoryRouter initialEntries={["/jobs"]}>
      <JobsPage />
    </MemoryRouter>,
  );
}

async function flushMicrotasksAndTimers(): Promise<void> {
  for (let index = 0; index < 5; index += 1) {
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(1);
  }
}

async function flushAsync(): Promise<void> {
  await act(async () => {
    await flushMicrotasksAndTimers();
  });
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
    await flushMicrotasksAndTimers();
  });
}

afterEach(() => {
  vi.useRealTimers();
});

describe("JobsPage poll-while-active two-tier preset", () => {
  it("uses the 10s idle discovery tier, shows a job started elsewhere, then resumes the 4s active tier", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    const running = makeJob({
      id: "job-new",
      kind: "detect_faces",
      status: "running",
      progress: 0.25,
      episode_id: EPISODE_ID,
    });
    listJobs
      .mockResolvedValueOnce(page([]))
      .mockResolvedValueOnce(page([running]))
      .mockResolvedValueOnce(page([running]));

    renderJobsPage();
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(screen.getByText("No jobs")).toBeInTheDocument();
    // Copy promise stays truthful: idle slow tier still discovers new jobs.
    expect(
      screen.getByText(/New jobs appear here automatically while this page is open/),
    ).toBeInTheDocument();

    // Idle: the 4s fast tick does not fire.
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(1);

    // At the 10s idle cadence the externally started job appears.
    await advance(6000);
    expect(listJobs).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Detect faces")).toBeInTheDocument();

    // Active job: the 4s fast tier resumes.
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(3);
  });

  it("drops from the 4s active tier to the 10s idle tier once jobs finish", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    const running = makeJob({
      id: "job-1",
      status: "running",
      progress: 0.5,
      episode_id: EPISODE_ID,
    });
    const finished = makeJob({
      id: "job-1",
      status: "succeeded",
      progress: 1,
      episode_id: EPISODE_ID,
    });
    listJobs
      .mockResolvedValueOnce(page([running]))
      .mockResolvedValueOnce(page([finished]))
      .mockResolvedValueOnce(page([finished]));

    renderJobsPage();
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);

    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(2);

    // Now idle: the next 4s slot does not fetch.
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(2);

    // The 10s idle cadence fires.
    await advance(6000);
    expect(listJobs).toHaveBeenCalledTimes(3);
  });
  it("resumes the 4s tier via the enqueue-path jobs.all() invalidation, before any 10s tick", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    const running = makeJob({
      id: "job-enqueued",
      kind: "detect_faces",
      status: "running",
      progress: 0.1,
      episode_id: EPISODE_ID,
    });
    listJobs.mockResolvedValueOnce(page([])).mockResolvedValue(page([running]));

    const { client } = renderJobsPage();
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(screen.getByText("No jobs")).toBeInTheDocument();

    // Idle: no 4s fast tick fires.
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(1);

    // Production enqueue path: useEpisodeJobs.enqueue runs its enqueueJob
    // mutation (started from an episode page) and then invalidates
    // QUERY_KEYS.jobs.all(). JobsPage's list key lives under ["jobs"], so
    // that same invalidation refetches this page immediately — this is not
    // JobsPage's own refresh()/refetch and not the 10s discovery tick.
    await act(async () => {
      await client.invalidateQueries({ queryKey: QUERY_KEYS.jobs.all() });
    });
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Detect faces")).toBeInTheDocument();

    // The freshly fetched active job re-arms the 4s fast tier.
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(3);
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(4);
  });

  it("stays on the 10s tier under the Done filter even though an active job exists outside it", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    const runningElsewhere = makeJob({
      id: "job-running",
      kind: "diarize_episode",
      status: "running",
      progress: 0.5,
      episode_id: EPISODE_ID,
    });
    const finished = makeJob({
      id: "job-done",
      kind: "detect_faces",
      status: "succeeded",
      progress: 1,
      episode_id: EPISODE_ID,
    });
    // Server-side filtering: the Done view only ever receives finished rows,
    // never the still-running job above.
    listJobs.mockImplementation(async (filters) =>
      filters?.status === "succeeded" ? page([finished]) : page([runningElsewhere]),
    );

    renderJobsPage();
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Diarize episode")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(2);
    expect(listJobs.mock.calls[1]?.[0]).toEqual(expect.objectContaining({ status: "succeeded" }));
    expect(screen.getByText("Detect faces")).toBeInTheDocument();
    expect(screen.queryByText("Diarize episode")).not.toBeInTheDocument();

    // Tier is computed from the filtered list: no active job is listed, so
    // the 4s fast tick does not fire even though one runs elsewhere...
    await advance(4000);
    expect(listJobs).toHaveBeenCalledTimes(2);

    // ...but the 10s discovery tier still polls the filtered list.
    await advance(6000);
    expect(listJobs).toHaveBeenCalledTimes(3);
  });
});
