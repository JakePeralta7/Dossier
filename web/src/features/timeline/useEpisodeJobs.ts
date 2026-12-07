import { useCallback, useEffect, useState } from 'react';
import { api, type AnalysisJobKind } from '../../api/client';
import type { Job } from '../../api/types';

const POLL_MS = 2500;

export interface EpisodeJobsState {
  jobs: Job[];
  error: unknown;
  refresh: () => Promise<void>;
  enqueue: (
    kind: AnalysisJobKind,
    params?: Record<string, unknown>,
  ) => Promise<Job>;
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
