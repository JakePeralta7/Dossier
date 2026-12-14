import { useCallback, useEffect, useState } from "react";
import { type AnalysisJobKind, api } from "../../api/client";
import type { Job } from "../../api/types";

const POLL_MS = 2500;

/**
 * Analysis-chain helpers (pure, over the polled job list).
 *
 * Jobs arrive newest-first from the API, so `find` returns the latest row.
 * A chain ROOT is an `analyze_episode` row whose params carry the chain
 * contract (`chain_stages`); a legacy pre-chain analyze_episode row has no
 * such params and is never misclassified as a root. Stage rows link back
 * via `params.chain_job_id`.
 */
export function chainStagesOf(job: Job): string[] {
  const stages = job.params?.chain_stages;
  return Array.isArray(stages)
    ? stages.filter((stage): stage is string => typeof stage === "string")
    : [];
}

export function isAnalysisChainRoot(job: Job): boolean {
  return job.kind === "analyze_episode" && Array.isArray(job.params?.chain_stages);
}

/** The newest chain root in the list (jobs are newest-first), or null. */
export function latestChainRoot(jobs: Job[]): Job | null {
  return jobs.find(isAnalysisChainRoot) ?? null;
}

/**
 * Whether this root can be resumed in place: re-POSTing analyze_episode
 * resumes a FAILED root from its failed stage (same root id), so the
 * timeline offers "Resume" instead of "Run" exactly in that case.
 */
export function isResumableChainRoot(job: Job | null | undefined): boolean {
  return job != null && isAnalysisChainRoot(job) && job.status === "failed";
}

/** Stage rows belonging to one chain root (params.chain_job_id link). */
export function chainStageRows(jobs: Job[], root: Job): Job[] {
  return jobs.filter((job) => job.params?.chain_job_id === root.id);
}

export interface EpisodeJobsState {
  jobs: Job[];
  error: unknown;
  refresh: () => Promise<void>;
  enqueue: (kind: AnalysisJobKind, params?: Record<string, unknown>) => Promise<Job>;
}

/** Poll the jobs endpoint for one episode and enqueue analysis kinds. */
export function useEpisodeJobs(episodeId: string): EpisodeJobsState {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<unknown>(null);

  const refresh = useCallback(async () => {
    if (!episodeId) return;
    try {
      const page = await api.listJobs({ episodeId, limit: 100 });
      setJobs(page.items);
      setError(null);
    } catch (err) {
      setError(err);
    }
  }, [episodeId]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const enqueue = useCallback(
    async (kind: AnalysisJobKind, params: Record<string, unknown> = {}) => {
      const job = await api.enqueueJob(kind, episodeId, params);
      await refresh();
      return job;
    },
    [episodeId, refresh],
  );

  return { jobs, error, refresh, enqueue };
}
