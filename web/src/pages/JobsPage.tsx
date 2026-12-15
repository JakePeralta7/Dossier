import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Badge,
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
import { type FormEvent, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { operatorMessage } from "../api/errors";
import { formatDateTime, isEpisodeUuid, jobKindLabel, jobStatusLabel } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { Job, JobStatus, Page } from "../api/types";

const STATUS_VARIANT: Record<JobStatus, "neutral" | "info" | "success" | "warning" | "danger"> = {
  queued: "info",
  running: "warning",
  succeeded: "success",
  failed: "danger",
  cancelled: "neutral",
};

const STATUS_FILTERS: Array<{ label: string; value: JobStatus | "" }> = [
  { label: "All", value: "" },
  { label: jobStatusLabel("queued"), value: "queued" },
  { label: jobStatusLabel("running"), value: "running" },
  { label: jobStatusLabel("succeeded"), value: "succeeded" },
  { label: jobStatusLabel("failed"), value: "failed" },
  { label: jobStatusLabel("cancelled"), value: "cancelled" },
];

export function JobsPage() {
  const queryClient = useQueryClient();
  const [status, setStatus] = useState<JobStatus | "">("");
  const [episodeInput, setEpisodeInput] = useState("");
  const [episodeFilter, setEpisodeFilter] = useState("");
  const [episodeError, setEpisodeError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState<string | null>(null);
  const filters = {
    episodeId: episodeFilter || undefined,
    status: status || undefined,
    limit: 100,
  };
  const jobsQuery = useQuery({
    queryKey: QUERY_KEYS.jobs.list(filters),
    queryFn: ({ signal }) => api.listJobs(filters, signal),
    refetchInterval: 4000,
  });
  const jobs = jobsQuery.data?.items ?? [];
  const total = jobsQuery.data?.total ?? 0;
  const loading = jobsQuery.isPending;
  const error = jobsQuery.error;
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
  };

  const clearEpisodeFilter = () => {
    setEpisodeInput("");
    setEpisodeFilter("");
    setEpisodeError(null);
  };

  const toggleJob = (job: Job) => {
    setExpandedId((current) => (current === job.id ? null : job.id));
  };

  const cancel = async (job: Job) => {
    setCancelling(job.id);
    try {
      await cancelJob.mutateAsync(job.id);
    } catch {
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
            onClick={() => setStatus(filter.value)}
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
          {loading ? (
            <Loading label="Loading jobs…" />
          ) : error ? (
            <ErrorState error={error} onRetry={() => void jobsQuery.refetch()} />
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
                  <li key={job.id} className="py-4 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            aria-expanded={isExpanded}
                            aria-controls={isExpanded ? detailId : undefined}
                            aria-label={`${jobKindLabel(job.kind)}, created ${formatDateTime(job.created_at) ?? "—"}`}
                            className="focus-ring touch-target flex cursor-pointer items-center gap-2 rounded-sm text-start"
                            onClick={() => toggleJob(job)}
                          >
                            {isExpanded ? (
                              <ChevronDown size={14} className="text-fg-subtle" />
                            ) : (
                              <ChevronRight size={14} className="text-fg-subtle" />
                            )}
                            <span className="font-medium text-fg">{jobKindLabel(job.kind)}</span>
                          </button>
                          <Badge variant={STATUS_VARIANT[job.status]}>
                            {jobStatusLabel(job.status)}
                          </Badge>
                        </div>
                        <p className="mt-1 text-xs text-fg-muted">
                          {formatDateTime(job.created_at) ?? "—"}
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
                          {Math.round(job.progress * 100)}%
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
                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                      <div
                        className={`h-full rounded-full ${
                          job.status === "failed" ? "bg-danger" : "bg-accent-500"
                        }`}
                        style={{ width: `${Math.max(2, job.progress * 100)}%` }}
                      />
                    </div>
                    {isExpanded ? (
                      <div id={detailId} className="mt-3 space-y-2">
                        <div className="space-y-1 text-xs text-fg-muted">
                          <p>Started: {formatDateTime(job.started_at) ?? "—"}</p>
                          <p>Finished: {formatDateTime(job.finished_at) ?? "—"}</p>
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
        </CardBody>
      </Card>
    </PageLayout>
  );
}
