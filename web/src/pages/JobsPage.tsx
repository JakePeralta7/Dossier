import { useEffect, useState, type FormEvent } from 'react';
import { ChevronDown, ChevronRight, ListChecks, X } from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  Badge,
  Button,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
} from '@ui';
import { api } from '../api/client';
import { formatDateTime, isEpisodeUuid } from '../api/format';
import type { Job, JobStatus } from '../api/types';

const STATUS_VARIANT: Record<JobStatus, 'neutral' | 'info' | 'success' | 'warning' | 'danger'> = {
  queued: 'info',
  running: 'warning',
  succeeded: 'success',
  failed: 'danger',
  cancelled: 'neutral',
};

const STATUS_FILTERS: Array<{ label: string; value: JobStatus | '' }> = [
  { label: 'All', value: '' },
  { label: 'Queued', value: 'queued' },
  { label: 'Running', value: 'running' },
  { label: 'Succeeded', value: 'succeeded' },
  { label: 'Failed', value: 'failed' },
  { label: 'Cancelled', value: 'cancelled' },
];

const PARAMS_PREVIEW_LIMIT = 2000;

function previewParams(params: Job['params']): string {
  const text = JSON.stringify(params, null, 2);
  return text.length > PARAMS_PREVIEW_LIMIT
    ? `${text.slice(0, PARAMS_PREVIEW_LIMIT)}…`
    : text;
}

export function JobsPage() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [total, setTotal] = useState(0);
  const [status, setStatus] = useState<JobStatus | ''>('');
  const [episodeInput, setEpisodeInput] = useState('');
  const [episodeFilter, setEpisodeFilter] = useState('');
  const [episodeError, setEpisodeError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [cancelling, setCancelling] = useState<string | null>(null);

  const load = async (quiet = false) => {
    if (!quiet) setLoading(true);
    setError(null);
    try {
      const page = await api.listJobs({
        episodeId: episodeFilter || undefined,
        status: status || undefined,
        limit: 100,
      });
      setJobs(page.items);
      setTotal(page.total);
    } catch (err) {
      setError(err);
    } finally {
      if (!quiet) setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [status, episodeFilter]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void load(true);
    }, 4000);
    return () => window.clearInterval(timer);
  }, [status, episodeFilter]);

  const applyEpisodeFilter = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmed = episodeInput.trim();
    if (trimmed && !isEpisodeUuid(trimmed)) {
      setEpisodeError('Enter a valid episode UUID.');
      return;
    }
    setEpisodeError(null);
    setEpisodeFilter(trimmed);
  };

  const clearEpisodeFilter = () => {
    setEpisodeInput('');
    setEpisodeFilter('');
    setEpisodeError(null);
  };

  const toggleJob = (job: Job) => {
    setExpandedId((current) => (current === job.id ? null : job.id));
  };

  const cancel = async (job: Job) => {
    setCancelling(job.id);
    try {
      const updated = await api.cancelJob(job.id);
      setJobs((current) => current.map((item) => (item.id === updated.id ? updated : item)));
    } catch {
      await load(true);
    } finally {
      setCancelling(null);
    }
  };

  return (
    <PageLayout
      title="Jobs"
      subtitle="Queue and progress"
      icon={<ListChecks className="text-fg-muted" size={22} />}
    >
      <div className="mb-4 flex flex-wrap gap-2">
        {STATUS_FILTERS.map((filter) => (
          <Button
            key={filter.value}
            size="sm"
            variant={status === filter.value ? 'primary' : 'ghost'}
            onClick={() => setStatus(filter.value)}
          >
            {filter.label}
          </Button>
        ))}
      </div>

      <form onSubmit={applyEpisodeFilter} className="mb-4 flex flex-wrap items-end gap-2">
        <div className="w-full sm:w-80">
          <Field label="Episode ID" error={episodeError ?? undefined}>
            <Input
              value={episodeInput}
              placeholder="123e4567-e89b-12d3-a456-426614174000"
              onChange={(event) => {
                setEpisodeInput(event.target.value);
                setEpisodeError(null);
              }}
            />
          </Field>
        </div>
        <Button type="submit" variant="secondary" size="sm">
          Filter
        </Button>
        {episodeInput || episodeFilter ? (
          <Button type="button" variant="ghost" size="sm" onClick={clearEpisodeFilter}>
            Clear
          </Button>
        ) : null}
      </form>

      <Card variant="bordered" padding="none">
        <CardHeader
          title="Queue"
          description={`${total} job${total === 1 ? '' : 's'} · CPU jobs run on worker, GPU jobs acquire a per-device lock before starting.`}
        />
        <CardBody>
          {loading ? (
            <Loading label="Loading jobs…" />
          ) : error ? (
            <ErrorState error={error} onRetry={() => void load()} />
          ) : jobs.length === 0 ? (
            <EmptyState
              title="No jobs"
              description="Run detection, diarization, exports or training (train worker required) from an episode or the models page."
              icon={<ListChecks size={28} />}
            />
          ) : (
            <ul className="divide-y divide-border">
              {jobs.map((job) => {
                const isExpanded = expandedId === job.id;
                const detailId = `job-detail-${job.id}`;
                return (
                  <li
                    key={job.id}
                    className="cursor-pointer py-4 first:pt-0 last:pb-0"
                    onClick={() => toggleJob(job)}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            aria-controls={isExpanded ? detailId : undefined}
                            aria-label={`${job.kind}, created ${formatDateTime(job.created_at) ?? '—'}`}
                            className="flex cursor-pointer items-center gap-2 text-start focus:outline-none focus:ring-1 focus:ring-accent-500/40"
                            onClick={(event) => {
                              event.stopPropagation();
                              toggleJob(job);
                            }}
                          >
                            {isExpanded ? (
                              <ChevronDown size={14} className="text-fg-subtle" />
                            ) : (
                              <ChevronRight size={14} className="text-fg-subtle" />
                            )}
                            <span className="font-medium text-fg">{job.kind}</span>
                          </button>
                          <Badge variant={STATUS_VARIANT[job.status]}>{job.status}</Badge>
                        </div>
                        <p className="mt-1 text-xs text-fg-muted">
                          {formatDateTime(job.created_at) ?? '—'}
                          {job.episode_id ? (
                            <>
                              {' · '}
                              <Link
                                to={`/episodes/${job.episode_id}`}
                                className="hover:text-accent-500"
                                onClick={(event) => event.stopPropagation()}
                              >
                                episode
                              </Link>
                            </>
                          ) : null}
                        </p>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs tabular-nums text-fg-muted">
                          {Math.round(job.progress * 100)}%
                        </span>
                        {job.status === 'queued' || job.status === 'running' ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            loading={cancelling === job.id}
                            onClick={(event) => {
                              event.stopPropagation();
                              void cancel(job);
                            }}
                          >
                            <X size={14} /> Cancel
                          </Button>
                        ) : null}
                      </div>
                    </div>
                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                      <div
                        className={`h-full rounded-full ${
                          job.status === 'failed' ? 'bg-danger' : 'bg-accent-500'
                        }`}
                        style={{ width: `${Math.max(2, job.progress * 100)}%` }}
                      />
                    </div>
                    {job.message ? (
                      <p className="mt-2 break-words text-xs text-fg-muted">{job.message}</p>
                    ) : null}
                    {isExpanded ? (
                      <div
                        id={detailId}
                        className="mt-3 space-y-2"
                        onClick={(event) => event.stopPropagation()}
                      >
                        <div className="space-y-1 text-xs text-fg-muted">
                          <p>Created: {formatDateTime(job.created_at) ?? '—'}</p>
                          <p>Started: {formatDateTime(job.started_at) ?? '—'}</p>
                          <p>Finished: {formatDateTime(job.finished_at) ?? '—'}</p>
                          {job.episode_id ? (
                            <p>
                              Episode:{' '}
                              <Link
                                to={`/episodes/${job.episode_id}`}
                                className="hover:text-accent-500"
                              >
                                {job.episode_id}
                              </Link>
                            </p>
                          ) : null}
                        </div>
                        <div>
                          <p className="mb-1 text-xs font-medium text-fg-muted">Params</p>
                          <pre className="max-h-80 overflow-auto rounded-lg bg-bg-inset p-3 text-xs text-fg">
                            {previewParams(job.params)}
                          </pre>
                        </div>
                      </div>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}
        </CardBody>
      </Card>
    </PageLayout>
  );
}
