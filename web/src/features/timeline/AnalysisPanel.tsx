import { Button, Card, CardBody, CardHeader, Loading } from "@ui";
import { Activity, FileText, Mic, ScanFace, Sparkles, Volume2 } from "lucide-react";
import { useState } from "react";
import type { AnalysisJobKind } from "../../api/client";
import { formatDateTime } from "../../api/format";
import type { Job } from "../../api/types";
import { useDelayedLoading } from "../../components/useDelayedLoading";
import {
  formatJobDuration,
  JobProgress,
  JobStatusPill,
  jobKindDisplayLabel,
  jobProgressPercent,
  UpdatingIndicator,
} from "./jobPresentation";
import {
  chainStageRows,
  chainStagesOf,
  isResumableChainRoot,
  latestChainRoot,
} from "./useEpisodeJobs";

const KINDS: {
  kind: AnalysisJobKind;
  label: string;
  description: string;
  icon: typeof ScanFace;
}[] = [
  {
    kind: "analyze_episode",
    label: "Analyze episode",
    description:
      "Faces, speaker turns and voiceprints in one pass, plus face matching and active-speaker detection when configured. Review in Identity review when it finishes.",
    icon: Sparkles,
  },
  {
    kind: "detect_faces",
    label: "Detect faces",
    description: "Sample the angles, find and group faces, and save face thumbnails.",
    icon: ScanFace,
  },
  {
    kind: "diarize_episode",
    label: "Diarize",
    description: "Find who speaks when, using each microphone recording.",
    icon: Mic,
  },
  {
    kind: "embed_voices",
    label: "Embed voices",
    description: "Save a voice sample for each speaker.",
    icon: Volume2,
  },
  {
    kind: "transcribe",
    label: "Transcribe",
    description:
      "Turn speech into the stored transcript and SRT captions, labelled by diarized speaker when available.",
    icon: FileText,
  },
  {
    kind: "detect_asd",
    label: "Active speaker",
    description: "Work out which face is speaking at each moment.",
    icon: Activity,
  },
];

export interface AnalysisPanelProps {
  jobs: Job[];
  onEnqueue: (kind: AnalysisJobKind) => Promise<unknown>;
  /**
   * Whether each sub-step's outputs already exist for the episode, derived by
   * the caller from loaded data (tracks/turns). A step with outputs but no
   * separate job is shown as done: attributed to Analyze episode (with its
   * time) only when a succeeded analyze job is recorded, otherwise with
   * neutral wording. The `analyze_episode` entry itself ignores this.
   */
  outputs?: Partial<Record<AnalysisJobKind, boolean>>;
  /** Tracks/turns still fetching: delayed spinner, never a premature empty line. */
  loading?: boolean;
  /** A background jobs refetch is in flight; shows a subtle Updating… line. */
  updating?: boolean;
}

export function AnalysisPanel({
  jobs,
  onEnqueue,
  outputs = {},
  loading = false,
  updating = false,
}: AnalysisPanelProps) {
  const showSpinner = useDelayedLoading(loading);
  const [busy, setBusy] = useState<AnalysisJobKind | null>(null);
  const [error, setError] = useState<string | null>(null);

  const latest = new Map<string, Job>();
  for (const job of jobs) {
    if (!latest.has(job.kind)) latest.set(job.kind, job);
  }
  // Attribution for outputs produced by the combined pipeline: the most
  // recent succeeded analyze job (jobs arrive newest-first).
  const analyzeJob = jobs.find(
    (job) => job.kind === "analyze_episode" && job.status === "succeeded",
  );
  const analyzeTime = analyzeJob ? formatJobTime(analyzeJob) : null;
  // Analysis chain: the latest chain root is the pipeline row; its stage
  // rows render as the detail list under the analyze card.
  const chainRoot = latestChainRoot(jobs);
  const chainRows = chainRoot ? chainStageRows(jobs, chainRoot) : [];

  const run = async (kind: AnalysisJobKind) => {
    setBusy(kind);
    setError(null);
    try {
      await onEnqueue(kind);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start the job.");
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card variant="bordered" padding="none">
      <CardHeader title="Analysis" description="Run a step to update the timeline." />
      <CardBody>
        {updating && !loading ? (
          <div className="mb-3">
            <UpdatingIndicator updating={updating} />
          </div>
        ) : null}
        {showSpinner ? (
          <Loading label="Loading analysis…" />
        ) : (
          <div aria-busy={loading || undefined} className="grid gap-3 md:grid-cols-2">
            {KINDS.map((entry) => {
              const job = latest.get(entry.kind);
              const running = job?.status === "queued" || job?.status === "running";
              const Icon = entry.icon;
              // Precedence: running > failed > succeeded (separate job) >
              // done from outputs > cancelled job > never. A failed separate
              // job therefore still surfaces its error even when stale outputs
              // from an earlier run are present.
              // Transcription never runs inside Analyze episode, so its done
              // state only ever comes from a separate transcribe job.
              const hasOutputs =
                entry.kind !== "analyze_episode" &&
                entry.kind !== "transcribe" &&
                outputs[entry.kind] === true;
              const showDone =
                hasOutputs && !running && job?.status !== "failed" && job?.status !== "succeeded";
              const jobTime = job ? formatJobTime(job) : null;
              const jobDuration = job ? formatJobDuration(job) : null;
              const jobPercent = job ? jobProgressPercent(job) : null;
              return (
                <div key={entry.kind} className="rounded-lg border border-border bg-bg-inset p-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 gap-2">
                      <Icon className="mt-0.5 shrink-0 text-fg-muted" size={16} />
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-fg">{entry.label}</p>
                        <p className="text-xs text-fg-muted">{entry.description}</p>
                      </div>
                    </div>
                    <Button
                      size="sm"
                      variant="secondary"
                      loading={busy === entry.kind}
                      disabled={running || busy !== null}
                      onClick={() => void run(entry.kind)}
                    >
                      {entry.kind === "analyze_episode" && isResumableChainRoot(chainRoot)
                        ? "Resume"
                        : "Run"}
                    </Button>
                  </div>
                  {showDone ? (
                    <p className="mt-3 text-caption text-fg-subtle">
                      <span className="font-medium text-success-700">
                        {analyzeJob ? "Ran via Analyze episode" : "Done — no separate run recorded"}
                      </span>
                      {analyzeJob && analyzeTime ? <span> · {analyzeTime}</span> : null}
                    </p>
                  ) : job ? (
                    <div className="mt-3 space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-caption text-fg-muted">
                        <JobStatusPill status={job.status} />
                        <span className="flex flex-wrap items-center gap-2">
                          {jobDuration ? <span>Took {jobDuration}</span> : null}
                          {jobTime ? <span className="text-fg-subtle">{jobTime}</span> : null}
                          <span>
                            {jobPercent != null ? `${Math.round(jobPercent)}%` : "Progress unknown"}
                          </span>
                        </span>
                      </div>
                      <JobProgress job={job} />
                      {job.status === "failed" && job.message ? (
                        <p className="break-words text-caption text-fg-subtle">{job.message}</p>
                      ) : null}
                    </div>
                  ) : loading ? null : (
                    <p className="mt-3 text-caption text-fg-subtle">No results yet.</p>
                  )}
                  {entry.kind === "analyze_episode" && chainRoot ? (
                    <ul aria-label="Analysis stages" className="mt-3 space-y-1">
                      {chainStagesOf(chainRoot).map((kind) => {
                        const row = chainRows.find((item) => item.kind === kind);
                        return (
                          <li
                            key={kind}
                            className="flex flex-wrap items-center justify-between gap-2 text-caption text-fg-muted"
                          >
                            <span>{jobKindDisplayLabel(kind)}</span>
                            {row ? (
                              <JobStatusPill status={row.status} />
                            ) : (
                              <JobStatusPill status="pending" />
                            )}
                          </li>
                        );
                      })}
                    </ul>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
        {error ? (
          <p role="alert" className="mt-3 text-sm text-danger-700">
            {error}
          </p>
        ) : null}
      </CardBody>
    </Card>
  );
}

function formatJobTime(job: Job): string | null {
  return formatDateTime(job.finished_at ?? job.started_at ?? job.created_at);
}
