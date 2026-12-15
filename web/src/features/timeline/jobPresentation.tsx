import { Badge, type BadgeVariant, Card, CardBody, CardHeader } from "@ui";
import {
  Ban,
  ChevronRight,
  CircleCheck,
  CircleHelp,
  CircleX,
  Clock,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";
import { formatDuration, jobKindLabel, jobStatusLabel } from "../../api/format";
import type { Job } from "../../api/types";
import { chainStageRows, chainStagesOf, latestChainRoot } from "./useEpisodeJobs";

/**
 * Display label for a job kind. Known kinds keep the shared registry label
 * from jobKindLabel; unknown kinds are humanized from the raw kind string
 * (mystery_kind becomes "Mystery kind") instead of collapsing every unknown
 * to an indistinguishable "Job".
 */
export function jobKindDisplayLabel(kind: string): string {
  const known = jobKindLabel(kind);
  if (known !== "Job") return known;
  const words = kind
    .split(/[_-]+/)
    .map((word) => word.trim())
    .filter(Boolean);
  if (words.length === 0) return "Job";
  const first = words[0];
  const capitalized = first.charAt(0).toLocaleUpperCase() + first.slice(1);
  return [capitalized, ...words.slice(1)].join(" ");
}

function parseTimeMs(value: string | null | undefined): number | null {
  if (!value) return null;
  const ms = new Date(value).getTime();
  return Number.isNaN(ms) ? null : ms;
}

/**
 * Wall-clock duration of a finished job from its started_at/finished_at
 * fields, formatted like an episode runtime. Null when either bound is
 * missing/invalid or the finish precedes the start — never fabricated.
 */
export function formatJobDuration(job: Pick<Job, "started_at" | "finished_at">): string | null {
  const started = parseTimeMs(job.started_at);
  const finished = parseTimeMs(job.finished_at);
  if (started == null || finished == null || finished < started) return null;
  return formatDuration((finished - started) / 1000);
}

const RELATIVE_UPPER_MS = 30 * 24 * 60 * 60 * 1000;

/**
 * Compact relative label ("just now", "30s ago", "2m ago", "3h ago",
 * "4d ago") for an ISO timestamp. Null when the value is invalid, in the
 * future by more than a few seconds, or more than 30 days old (callers show
 * the absolute date then). nowMs is injectable for tests.
 */
export function formatRelativeTime(
  value: string | null | undefined,
  nowMs: number = Date.now(),
): string | null {
  const then = parseTimeMs(value);
  if (then == null) return null;
  const diff = nowMs - then;
  if (diff < -10_000 || diff > RELATIVE_UPPER_MS) return null;
  if (diff < 10_000) return "just now";
  const seconds = Math.floor(diff / 1000);
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

/** Progress as a clamped percent, or null when the API value is not a finite number. */
export function jobProgressPercent(job: Pick<Job, "progress">): number | null {
  const progress = job.progress;
  if (typeof progress !== "number" || !Number.isFinite(progress)) return null;
  return Math.min(100, Math.max(0, progress * 100));
}

const STATUS_META: Record<
  string,
  { variant: BadgeVariant; Icon: typeof Clock; spinning?: boolean }
> = {
  queued: { variant: "info", Icon: Clock },
  running: { variant: "warning", Icon: LoaderCircle, spinning: true },
  succeeded: { variant: "success", Icon: CircleCheck },
  failed: { variant: "danger", Icon: CircleX },
  cancelled: { variant: "neutral", Icon: Ban },
  pending: { variant: "neutral", Icon: Clock },
};

/**
 * Status pill with icon AND text, so status is never conveyed by color
 * alone. "pending" is the not-yet-started chain stage label; unknown
 * statuses render generically as "Unknown".
 */
export function JobStatusPill({ status }: { status: string }) {
  const meta = STATUS_META[status] ?? { variant: "neutral" as BadgeVariant, Icon: CircleHelp };
  const Icon = meta.Icon;
  const label = status === "pending" ? "Pending" : jobStatusLabel(status);
  return (
    <Badge variant={meta.variant}>
      <span className="inline-flex items-center gap-1">
        <Icon
          aria-hidden="true"
          size={12}
          className={meta.spinning ? "animate-spin motion-reduce:animate-none" : undefined}
        />
        {label}
      </span>
    </Badge>
  );
}

/**
 * Progress bar for a job. Determinate (with aria-valuenow) when the API
 * reports a finite progress value; indeterminate — still a labelled
 * progressbar, just without a value — when it does not.
 */
export function JobProgress({
  job,
  label,
}: {
  job: Pick<Job, "progress" | "status" | "kind">;
  label?: string;
}) {
  const name = label ?? `${jobKindDisplayLabel(job.kind)} progress`;
  const percent = jobProgressPercent(job);
  if (percent == null) {
    return (
      <div
        role="progressbar"
        aria-label={name}
        aria-valuetext="Progress not reported"
        className="h-1.5 w-full overflow-hidden rounded-full bg-bg-muted"
      >
        <div className="h-full w-2/5 animate-pulse rounded-full bg-accent-500 motion-reduce:animate-none" />
      </div>
    );
  }
  const fill =
    job.status === "failed"
      ? "bg-danger-500"
      : job.status === "succeeded"
        ? "bg-success-500"
        : job.status === "cancelled"
          ? "bg-fg-muted"
          : "bg-accent-500";
  return (
    <div
      role="progressbar"
      aria-label={name}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(percent)}
      aria-valuetext={`${Math.round(percent)}%`}
      className="h-1.5 w-full overflow-hidden rounded-full bg-bg-muted"
    >
      <div className={`h-full rounded-full ${fill}`} style={{ width: `${percent}%` }} />
    </div>
  );
}

/** Subtle "Updating…" affordance driven by query refetch state (e.g. polling). */
export function UpdatingIndicator({ updating }: { updating: boolean }) {
  if (!updating) return null;
  return (
    <span className="inline-flex items-center gap-1 text-caption text-fg-muted">
      <RefreshCw aria-hidden="true" size={12} className="animate-spin motion-reduce:animate-none" />
      Updating…
    </span>
  );
}

export interface PipelineStage {
  kind: string;
  label: string;
  status: string;
  job: Job | null;
}

/**
 * Canonical episode-pipeline order for standalone job kinds. Only kinds
 * actually present in jobs become stages — this order never invents a
 * stage that has no recorded job.
 */
const CANONICAL_STAGE_ORDER = [
  "transcribe",
  "diarize_episode",
  "detect_faces",
  "detect_asd",
  "detect_asd_program",
  "detect_asd_others",
  "backfill_asd_tracks",
  "embed_faces",
  "embed_voices",
  "analyze_episode",
  "export_labels",
  "filmcraft_build",
  "filmcraft_render",
  "filmcraft_export",
  "export_pensieve",
] as const;

/**
 * Derive the at-a-glance pipeline stages for one episode from its jobs.
 *
 * With an analysis chain root (analyze_episode carrying
 * params.chain_stages), the stages are exactly that API-declared order;
 * each stage takes the status of its linked stage row
 * (params.chain_job_id), or "pending" when the row does not exist yet.
 * Chain mode shows ONLY those declared stages: standalone recorded jobs
 * outside the latest chain (a separately started transcribe job, or a
 * detect_faces row not linked to the root) are excluded from the strip
 * even though they exist; they remain visible in the AnalysisPanel step
 * cards on the episode page.
 *
 * Without a chain root, the stages are the distinct kinds present in the
 * job list (jobs arrive newest-first, so the first row per kind is the
 * latest), ordered canonically; unknown kinds keep their first-seen order
 * after all known kinds and render with a humanized label.
 *
 * A stage therefore always corresponds to a recorded job or to a stage the
 * API itself declared in chain_stages — never to an assumed step.
 */
export function derivePipelineStages(jobs: Job[]): PipelineStage[] {
  const chainRoot = latestChainRoot(jobs);
  if (chainRoot) {
    const rows = chainStageRows(jobs, chainRoot);
    const seen = new Set<string>();
    const stages: PipelineStage[] = [];
    for (const kind of chainStagesOf(chainRoot)) {
      if (seen.has(kind)) continue;
      seen.add(kind);
      const row = rows.find((item) => item.kind === kind) ?? null;
      stages.push({
        kind,
        label: jobKindDisplayLabel(kind),
        status: row?.status ?? "pending",
        job: row,
      });
    }
    return stages;
  }
  const latestByKind = new Map<string, Job>();
  for (const job of jobs) {
    if (!latestByKind.has(job.kind)) latestByKind.set(job.kind, job);
  }
  const canonicalIndex = new Map<string, number>(
    CANONICAL_STAGE_ORDER.map((kind, index) => [kind, index]),
  );
  const encounterOrder = new Map<string, number>();
  let counter = 0;
  for (const kind of latestByKind.keys()) {
    encounterOrder.set(kind, counter);
    counter += 1;
  }
  return [...latestByKind.values()]
    .sort((a, b) => {
      const rankA = canonicalIndex.get(a.kind) ?? CANONICAL_STAGE_ORDER.length;
      const rankB = canonicalIndex.get(b.kind) ?? CANONICAL_STAGE_ORDER.length;
      if (rankA !== rankB) return rankA - rankB;
      return (encounterOrder.get(a.kind) ?? 0) - (encounterOrder.get(b.kind) ?? 0);
    })
    .map((job) => ({
      kind: job.kind,
      label: jobKindDisplayLabel(job.kind),
      status: job.status,
      job,
    }));
}

/**
 * At-a-glance pipeline strip for an episode detail page. Renders nothing
 * when no stage can be derived from the recorded jobs, rather than implying
 * a pipeline that has not run.
 */
export function PipelineStages({ jobs, updating = false }: { jobs: Job[]; updating?: boolean }) {
  const stages = derivePipelineStages(jobs);
  if (stages.length === 0) return null;
  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Pipeline"
        description="Latest analysis chain (API-declared order) or recorded job stages for this episode. Chain stages whose job has not started yet show as Pending; standalone jobs outside the latest chain are not shown here."
        {...(updating ? { actions: <UpdatingIndicator updating={updating} /> } : {})}
      />
      <CardBody>
        <ol aria-label="Pipeline stages" className="flex flex-wrap items-stretch gap-2">
          {stages.map((stage, index) => (
            <li key={stage.kind} className="flex min-w-0 items-center gap-2">
              {index > 0 ? (
                <ChevronRight aria-hidden="true" size={14} className="shrink-0 text-fg-subtle" />
              ) : null}
              <div className="min-w-0 rounded-md border border-border bg-bg-inset px-2.5 py-2">
                <p className="truncate text-sm font-medium text-fg">{stage.label}</p>
                <div className="mt-1">
                  <JobStatusPill status={stage.status} />
                </div>
              </div>
            </li>
          ))}
        </ol>
      </CardBody>
    </Card>
  );
}
