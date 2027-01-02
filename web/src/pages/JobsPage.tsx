import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Breadcrumbs,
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
} from "@ui";
import { ChevronDown, ChevronRight, ListChecks, X } from "lucide-react";
import { type FormEvent, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { api } from "../api/client";
import { operatorMessage } from "../api/errors";
import { formatDateTime, isEpisodeUuid, jobStatusLabel } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { Job, JobStatus, Page } from "../api/types";
import { hasActiveJobs, POLL_WHILE_ACTIVE, pollWhileActive } from "../core/registry";
import {
  formatJobDuration,
  formatRelativeTime,
  JobProgress,
  JobStatusPill,
  jobKindDisplayLabel,
  jobProgressPercent,
  UpdatingIndicator,
} from "../features/timeline/jobPresentation";

const STATUS_FILTERS: Array<{ label: string; value: JobStatus | "" }> = [
  { label: "All", value: "" },
  { label: jobStatusLabel("queued"), value: "queued" },
  { label: jobStatusLabel("running"), value: "running" },
  { label: jobStatusLabel("succeeded"), value: "succeeded" },
  { label: jobStatusLabel("failed"), value: "failed" },
  { label: jobStatusLabel("cancelled"), value: "cancelled" },
];

const PAGE_SIZE = 100;

export function JobsPage() {
  const queryClient = useQueryClient();
  const [status, setStatus] = useState<JobStatus | "">("");
  const [episodeInput, setEpisodeInput] = useState("");
  const [episodeFilter, setEpisodeFilter] = useState("");
  const [episodeError, setEpisodeError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const filters = {
    episodeId: episodeFilter || undefined,
    status: status || undefined,
    limit: PAGE_SIZE,
    offset,
  };
  const jobsQuery = useQuery({
    queryKey: QUERY_KEYS.jobs.list(filters),
    queryFn: ({ signal }) => api.listJobs(filters, signal),
    // Keep the previous page visible while loading the next/previous offset.
    // Do not keep stale data across filter changes (offset is reset in handlers).
    placeholderData: offset > 0 ? keepPreviousData : undefined,
    // Two-tier preset computed from this query's FILTERED items only: 4s
    // while a listed job is queued/running, else the 10s discovery tier.
    // Accepted edge: a status/episode filter excluding active jobs stays
    // on 10s even if active jobs exist elsewhere — no unfiltered probe
    // query exists here, and adding an always-on one would roughly double
    // this page's requests for a filtered view. The 10s tier still runs,
    // so new matching jobs appear automatically within ~10s.
    refetchInterval: (query) =>
      pollWhileActive(POLL_WHILE_ACTIVE.jobsList, hasActiveJobs(query.state.data?.items)),
  });
  const jobs = jobsQuery.data?.items ?? [];
  const total = jobsQuery.data?.total ?? 0;
  const loading = jobsQuery.isPending;
  const error = jobsQuery.error;
  const hasNextPage = offset + jobs.length < total;
  const hasPreviousPage = offset > 0;

  // Clamp offset when a settled page is past the end (e.g. jobs removed after
  // refresh). Guarded to avoid loops: only when data is settled and empty.
  useEffect(() => {
    if (jobsQuery.isFetching || jobsQuery.error) return;
    if (
      offset > 0 &&
      jobsQuery.data &&
      jobsQuery.data.items.length === 0 &&
      jobsQuery.data.total > 0
    ) {
      setOffset(0);
    }
  }, [jobsQuery.isFetching, jobsQuery.error, jobsQuery.data, offset]);

  const cancelJob = useMutation({
    mutationFn: (jobId: string) => api.cancelJob(jobId),
    onSuccess: (updated) => {
      queryClient.setQueryData<Page<Job>>(QUERY_KEYS.jobs.list(filters), (current) =>
        current
          ? {
              ...current,
              items: current.items.map((item) => (item.id === updated.id ? updated : item)),
            }
          : current,
      );
      void queryClient.invalidateQueries({ queryKey: QUERY_KEYS.jobs.all() });
    },
  });

  const applyEpisodeFilter = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmed = episodeInput.trim();
    if (trimmed && !isEpisodeUuid(trimmed)) {
      setEpisodeError("Enter a valid episode ID.");
      return;
    }
    setEpisodeError(null);
    setEpisodeFilter(trimmed);
    setOffset(0);
  };

  const clearEpisodeFilter = () => {
    setEpisodeInput("");
    setEpisodeFilter("");
    setEpisodeError(null);
    setOffset(0);
  };

  const clearAllFilters = () => {
    setStatus("");
    setEpisodeInput("");
    setEpisodeFilter("");
    setEpisodeError(null);
    setOffset(0);
  };

  const toggleJob = (job: Job) => {
    setExpandedId((current) => (current === job.id ? null : job.id));
  };

  const cancel = async (job: Job) => {
    setCancelling(job.id);
    try {
      await cancelJob.mutateAsync(job.id);
    } catch {
      toast.error("Could not cancel the job. Try again.");
      await jobsQuery.refetch();
    } finally {
      setCancelling(null);
    }
  };

  return (
    <PageLayout
      title="Jobs"
      subtitle="Queue and progress"
      breadcrumbs={<Breadcrumbs items={[{ label: "Jobs" }]} />}
      icon={<ListChecks className="text-fg-muted" size={22} />}
    >
      <div className="mb-4 flex flex-wrap gap-2">
        {STATUS_FILTERS.map((filter) => (
          <Button
            key={filter.value}
            size="sm"
            className="touch-target"
            variant={status === filter.value ? "primary" : "ghost"}
            onClick={() => {
              setStatus(filter.value);
              setOffset(0);
            }}
          >
            {filter.label}
          </Button>
        ))}
      </div>

      <form onSubmit={applyEpisodeFilter} className="mb-4 flex flex-wrap items-end gap-2">
        <div className="w-full sm:w-80">
          <Field label="Episode" error={episodeError ?? undefined}>
            <Input
              value={episodeInput}
              onChange={(event) => {
                setEpisodeInput(event.target.value);
                setEpisodeError(null);
              }}
            />
          </Field>
        </div>
        <Button type="submit" variant="secondary" size="sm" className="touch-target">
          Filter
        </Button>
        {episodeInput || episodeFilter ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="touch-target"
            onClick={clearEpisodeFilter}
          >
            Clear
          </Button>
        ) : null}
      </form>

      <Card variant="bordered" padding="none">
        <CardHeader
          title="Queue"
          description={`${total} job${total === 1 ? "" : "s"} · CPU jobs run on worker, GPU jobs acquire a per-device lock before starting.`}
        />
        <CardBody>
          {jobsQuery.isFetching && !loading && jobs.length > 0 ? (
            <div className="mb-3">
              <UpdatingIndicator updating={true} />
            </div>
          ) : null}
          {loading ? (
            <Loading label="Loading jobs…" />
          ) : error ? (
            <ErrorState error={error} onRetry={() => void jobsQuery.refetch()} />
          ) : jobs.length === 0 ? (
            status || episodeFilter ? (
              <EmptyState
                title="No jobs match these filters"
                description="No recorded jobs match this status or episode. Clear the filters, or start a job from an episode page."
                icon={<ListChecks size={28} />}
                action={
                  <Button type="button" variant="secondary" size="sm" onClick={clearAllFilters}>
                    Clear filters
                  </Button>
                }
              />
            ) : (
              <EmptyState
                title="No jobs"
                description="Run detection, diarization, exports or training (train worker required) from an episode or the models page. New jobs appear here automatically while this page is open."
                icon={<ListChecks size={28} />}
              />
            )
          ) : (
            <ul className="divide-y divide-border">
              {jobs.map((job) => {
                const isExpanded = expandedId === job.id;
                const detailId = `job-detail-${job.id}`;
                const kindLabel = jobKindDisplayLabel(job.kind);
                const percent = jobProgressPercent(job);
                const duration = formatJobDuration(job);
                const createdRelative = formatRelativeTime(job.created_at);
                return (
                  <li key={job.id} className="py-4 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            aria-controls={isExpanded ? detailId : undefined}
                            aria-label={`${kindLabel}, created ${formatDateTime(job.created_at) ?? "—"}`}
                            className="focus-ring touch-target flex cursor-pointer items-center gap-2 rounded-sm text-start"
                            onClick={() => toggleJob(job)}
                          >
                            {isExpanded ? (
                              <ChevronDown size={14} className="text-fg-subtle" />
                            ) : (
                              <ChevronRight size={14} className="text-fg-subtle" />
                            )}
                            <span className="font-medium text-fg">{kindLabel}</span>
                          </button>
                          <JobStatusPill status={job.status} />
                        </div>
                        <p className="mt-1 text-xs text-fg-muted">
                          {formatDateTime(job.created_at) ?? "—"}
                          {createdRelative ? <> · {createdRelative}</> : null}
                          {job.episode_id ? (
                            <>
                              {" · "}
                              <Link
                                to={`/episodes/${job.episode_id}`}
                                className="hover:text-accent-500"
                              >
                                Open episode
                              </Link>
                            </>
                          ) : null}
                        </p>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs tabular-nums text-fg-muted">
                          {percent != null ? `${Math.round(percent)}%` : "Progress unknown"}
                        </span>
                        {job.status === "queued" || job.status === "running" ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="touch-target"
                            loading={cancelling === job.id}
                            onClick={() => void cancel(job)}
                          >
                            <X size={14} /> Cancel
                          </Button>
                        ) : null}
                      </div>
                    </div>
                    <div className="mt-2">
                      <JobProgress job={job} label={`${kindLabel} progress`} />
                    </div>
                    {isExpanded ? (
                      <div id={detailId} className="mt-3 space-y-2">
                        <div className="space-y-1 text-xs text-fg-muted">
                          <p>Started: {formatDateTime(job.started_at) ?? "—"}</p>
                          <p>Finished: {formatDateTime(job.finished_at) ?? "—"}</p>
                          {duration ? <p>Duration: {duration}</p> : null}
                        </div>
                        {job.status === "failed" && job.message ? (
                          <p className="break-words text-xs text-fg-muted">
                            {operatorMessage(job.message)}
                          </p>
                        ) : null}
                      </div>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}
          {(jobs.length > 0 || offset > 0) &&
          !loading &&
          !error &&
          (hasPreviousPage || hasNextPage || offset > 0) ? (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
              <p className="text-xs text-fg-muted">
                {jobs.length > 0
                  ? `Showing ${offset + 1}–${offset + jobs.length} of ${total}`
                  : `No results on this page · ${total} total`}
              </p>
              <div className="flex items-center gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  className="touch-target"
                  disabled={!hasPreviousPage}
                  onClick={() => setOffset((current) => Math.max(0, current - PAGE_SIZE))}
                >
                  Previous
                </Button>
                {hasNextPage ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    className="touch-target"
                    onClick={() => setOffset((current) => current + PAGE_SIZE)}
                  >
                    Load more
                  </Button>
                ) : jobs.length === 0 && offset > 0 ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    className="touch-target"
                    onClick={() => setOffset(0)}
                  >
                    First page
                  </Button>
                ) : (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    className="touch-target"
                    disabled
                    onClick={() => setOffset((current) => current + PAGE_SIZE)}
                  >
                    Load more
                  </Button>
                )}
              </div>
            </div>
          ) : null}
        </CardBody>
      </Card>
    </PageLayout>
  );
}
