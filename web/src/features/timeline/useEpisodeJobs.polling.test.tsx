import { QueryClient } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import type { Job, Page } from "../../api/types";
import { makeJob } from "../../test/fixtures";
import { TestQueryProvider } from "../../test/query";
import { useEpisodeJobs } from "./useEpisodeJobs";

vi.mock("../../api/client", () => ({
  api: {
    listJobs: vi.fn(),
    enqueueJob: vi.fn(),
  },
}));

const listJobs = vi.mocked(api.listJobs);
const enqueueJob = vi.mocked(api.enqueueJob);

function page(jobs: Job[]): Page<Job> {
  return { items: jobs, total: jobs.length, limit: 100, offset: 0 };
}

function makeClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { staleTime: 30_000, refetchOnWindowFocus: false, retry: false },
      mutations: { retry: false },
    },
  });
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

describe("useEpisodeJobs polling preset", () => {
  it("stops polling when no queued or running job remains", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    listJobs.mockResolvedValue(
      page([makeJob({ id: "done", status: "succeeded", episode_id: "ep-1" })]),
    );
    const client = makeClient();
    const { result, unmount } = renderHook(() => useEpisodeJobs("ep-1"), {
      wrapper: ({ children }) => <TestQueryProvider client={client}>{children}</TestQueryProvider>,
    });
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(result.current.jobs).toHaveLength(1);

    await advance(2500);
    await advance(2500 * 4);
    expect(listJobs).toHaveBeenCalledTimes(1);
    unmount();
  });

  it("polls every 2.5s while active, stops when finished, and resumes after a refresh sees active work", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    const running = makeJob({
      id: "job-1",
      status: "running",
      progress: 0.5,
      episode_id: "ep-1",
    });
    const finished = makeJob({
      id: "job-1",
      status: "succeeded",
      progress: 1,
      episode_id: "ep-1",
    });
    const queued = makeJob({
      id: "job-2",
      status: "queued",
      progress: 0,
      episode_id: "ep-1",
    });
    listJobs
      .mockResolvedValueOnce(page([running]))
      .mockResolvedValueOnce(page([running]))
      .mockResolvedValueOnce(page([finished]));

    const client = makeClient();
    const { result, unmount } = renderHook(() => useEpisodeJobs("ep-1"), {
      wrapper: ({ children }) => <TestQueryProvider client={client}>{children}</TestQueryProvider>,
    });
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);

    // Active: the 2.5s fast tier is armed.
    await advance(2500);
    expect(listJobs).toHaveBeenCalledTimes(2);
    await advance(2500);
    expect(listJobs).toHaveBeenCalledTimes(3);
    expect(result.current.jobs[0]?.status).toBe("succeeded");

    // Idle: polling stops entirely; no interval fires while time passes.
    await advance(2500 * 6);
    expect(listJobs).toHaveBeenCalledTimes(3);

    // Active work discovered on refresh re-arms the fast tier.
    listJobs.mockResolvedValue(page([queued]));
    await act(async () => {
      await result.current.refresh();
    });
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(4);
    expect(result.current.jobs[0]?.status).toBe("queued");
    await advance(2500);
    expect(listJobs).toHaveBeenCalledTimes(5);
    unmount();
  });
  it("resumes the 2.5s tier via the real enqueue path (mutation + invalidations), not refresh()", async () => {
    vi.useFakeTimers();
    listJobs.mockReset();
    enqueueJob.mockReset();
    const finished = makeJob({ id: "done", status: "succeeded", episode_id: "ep-1" });
    const queued = makeJob({
      id: "job-enqueued",
      kind: "detect_faces",
      status: "queued",
      progress: 0,
      episode_id: "ep-1",
    });
    listJobs.mockResolvedValueOnce(page([finished])).mockResolvedValue(page([queued]));
    enqueueJob.mockResolvedValue(queued);

    const client = makeClient();
    const { result, unmount } = renderHook(() => useEpisodeJobs("ep-1"), {
      wrapper: ({ children }) => <TestQueryProvider client={client}>{children}</TestQueryProvider>,
    });
    await flushAsync();
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(result.current.jobs[0]?.status).toBe("succeeded");

    // Idle: the episode preset (idleIntervalMs=false) never polls, however
    // much fake time passes, and nothing has been enqueued yet.
    await advance(2500 * 4);
    expect(listJobs).toHaveBeenCalledTimes(1);
    expect(enqueueJob).not.toHaveBeenCalled();

    // Production enqueue path: useEpisodeJobs.enqueue runs the enqueueJob
    // mutation, then invalidates episodes.jobs(episodeId) and jobs.all().
    // The first invalidation refetches this query despite staleTime/idle —
    // no refresh() call is involved.
    let enqueuedJob: Job | undefined;
    await act(async () => {
      enqueuedJob = await result.current.enqueue("detect_faces");
    });
    await flushAsync();
    expect(enqueueJob).toHaveBeenCalledTimes(1);
    expect(enqueueJob).toHaveBeenCalledWith("detect_faces", "ep-1", {});
    expect(enqueuedJob?.id).toBe("job-enqueued");
    expect(listJobs).toHaveBeenCalledTimes(2);
    expect(result.current.jobs[0]?.status).toBe("queued");

    // The fresh active data re-arms the 2.5s fast tier.
    await advance(2500);
    expect(listJobs).toHaveBeenCalledTimes(3);
    await advance(2500);
    expect(listJobs).toHaveBeenCalledTimes(4);
    unmount();
  });
});
