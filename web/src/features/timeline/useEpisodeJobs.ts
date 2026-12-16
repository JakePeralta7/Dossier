import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import { type AnalysisJobKind, api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Job } from "../../api/types";
import { hasActiveJobs, POLL_WHILE_ACTIVE, pollWhileActive } from "../../core/registry";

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
  /**
   * True while a background refetch (the poll below) is in flight after the
   * first load settled — drives a subtle "Updating…" affordance without a
   * spinner storm.
   */
  updating: boolean;
  refresh: () => Promise<void>;
  enqueue: (kind: AnalysisJobKind, params?: Record<string, unknown>) => Promise<Job>;
}

/** Poll the jobs endpoint for one episode and enqueue analysis kinds. */
export function useEpisodeJobs(episodeId: string): EpisodeJobsState {
  const queryClient = useQueryClient();
  const jobsQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.jobs(episodeId),
    queryFn: ({ signal }) => api.listJobs({ episodeId, limit: 100 }, signal),
    enabled: Boolean(episodeId),
    // Poll only while this episode has a queued/running job; stop once idle
    // (enqueue and manual refresh invalidate the query and resume polling if
    // the fresh response shows active work again).
    refetchInterval: (query) =>
      pollWhileActive(POLL_WHILE_ACTIVE.episodeJobs, hasActiveJobs(query.state.data?.items)),
  });
  const jobs = jobsQuery.data?.items ?? [];
  const refresh = useCallback(async () => {
    await jobsQuery.refetch();
  }, [jobsQuery]);

  const enqueueMut = useMutation({
    mutationFn: (vars: { kind: AnalysisJobKind; params: Record<string, unknown> }) =>
      api.enqueueJob(vars.kind, episodeId, vars.params),
  });

  const enqueue = useCallback(
    async (kind: AnalysisJobKind, params: Record<string, unknown> = {}) => {
      const job = await enqueueMut.mutateAsync({ kind, params });
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.jobs(episodeId) });
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.jobs.all() });
      return job;
    },
    [episodeId, enqueueMut, queryClient],
  );

  return {
    jobs,
    error: jobsQuery.error,
    updating: jobsQuery.isFetching && !jobsQuery.isPending,
    refresh,
    enqueue,
  };
}
