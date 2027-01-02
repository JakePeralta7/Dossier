import type { BadgeVariant } from "@ui";
import {
  Activity,
  Ban,
  CircleCheck,
  CircleHelp,
  CircleX,
  Clock,
  FileText,
  Film,
  Images,
  LoaderCircle,
  type LucideIcon,
  Mic,
  ScanFace,
  Sparkles,
  Volume2,
} from "lucide-react";

import type { BackendJobKindId } from "./jobKinds.generated";

/**
 * Single presentation registry for backend job kinds and statuses.
 *
 * Backend task kinds come from the composition-root plugin catalog and are
 * generated into `jobKinds.generated.ts` by `tools/export_job_kinds.py`
 * (freshness checked by the backend test suite). `JOB_KIND_META` must cover
 * every generated kind exactly; `jobKinds.contract.test.ts` pins the key set.
 *
 * `label` is the canonical label used wherever a job is named (job lists,
 * pipeline stages). `enqueueLabel`, when present, is the shorter heading
 * the episode AnalysisPanel cards have always shown for that step; it is
 * preserved verbatim rather than silently relabelled.
 */
export interface JobKindMeta {
  label: string;
  /** AnalysisPanel card heading when it differs from the canonical label. */
  enqueueLabel?: string;
  /** AnalysisPanel card body copy, where a card exists. */
  description?: string;
  /** Card/button icon, where a surface renders one. */
  icon?: LucideIcon;
  /** Index in the canonical episode pipeline order; absent off-pipeline. */
  stageOrder?: number;
  /** Enqueueable from the UI (the old `AnalysisJobKind` set). */
  enqueueFrom?: boolean;
}

export const JOB_KIND_META = {
  analyze_episode: {
    label: "Analyze episode",
    description:
      "Faces, speaker turns and voiceprints in one pass, plus face matching and active-speaker detection when configured. Review in Identity review when it finishes.",
    icon: Sparkles,
    stageOrder: 9,
    enqueueFrom: true,
  },
  detect_faces: {
    label: "Detect faces",
    description: "Sample the angles, find and group faces, and save face thumbnails.",
    icon: ScanFace,
    stageOrder: 2,
    enqueueFrom: true,
  },
  diarize_episode: {
    label: "Diarize episode",
    enqueueLabel: "Diarize",
    description: "Find who speaks when, using each microphone recording.",
    icon: Mic,
    stageOrder: 1,
    enqueueFrom: true,
  },
  embed_voices: {
    label: "Embed voices",
    description: "Save a voice sample for each speaker.",
    icon: Volume2,
    stageOrder: 8,
    enqueueFrom: true,
  },
  embed_faces: {
    label: "Embed faces",
    stageOrder: 7,
  },
  detect_asd: {
    label: "Detect active speaker",
    enqueueLabel: "Active speaker",
    description: "Work out which face is speaking at each moment.",
    icon: Activity,
    stageOrder: 3,
    enqueueFrom: true,
  },
  detect_asd_program: {
    label: "Detect active speaker (program)",
    stageOrder: 4,
  },
  detect_asd_others: {
    label: "Detect active speaker (others)",
    stageOrder: 5,
  },
  backfill_asd_tracks: {
    label: "Relink face tracks",
    stageOrder: 6,
  },
  filmcraft_build: {
    label: "Build edit project",
    stageOrder: 11,
  },
  filmcraft_render: {
    label: "Render edit stills",
    icon: Images,
    stageOrder: 12,
    enqueueFrom: true,
  },
  filmcraft_export: {
    label: "Export edited video",
    icon: Film,
    stageOrder: 13,
    enqueueFrom: true,
  },
  transcribe: {
    label: "Transcribe episode",
    enqueueLabel: "Transcribe",
    description:
      "Turn speech into the stored transcript and SRT captions, labelled by diarized speaker when available.",
    icon: FileText,
    stageOrder: 0,
    enqueueFrom: true,
  },
  export_labels: {
    label: "Export labels",
    stageOrder: 10,
  },
  export_roster_bundle: {
    label: "Export roster bundle",
    stageOrder: 14,
  },
  gc_resources: {
    label: "Clean up unused resources",
  },
  gc_exports: {
    label: "Clean up old exports",
  },
  reconcile_jobs: {
    label: "Repair stuck jobs",
  },
  eval_run: {
    label: "Evaluate model",
  },
  train_voice: {
    label: "Train voice model",
  },
  train_asd: {
    label: "Train active-speaker model",
  },
} as const satisfies Record<BackendJobKindId, JobKindMeta>;

/** Every backend job kind (the `@register_task` set). */
export type JobKindId = keyof typeof JOB_KIND_META;

/** Kinds enqueueable from the UI, derived from the `enqueueFrom` flags. */
export type AnalysisJobKind = {
  [K in JobKindId]: (typeof JOB_KIND_META)[K] extends { enqueueFrom: true } ? K : never;
}[JobKindId];

/**
 * Presentation meta for a kind. Unknown kinds keep the humanized fallback
 * the timeline has always used (`mystery_kind` becomes "Mystery kind",
 * empty becomes "Job") instead of collapsing to one indistinguishable label.
 */
export function jobKindMeta(kind: string): JobKindMeta {
  const known = (JOB_KIND_META as Readonly<Record<string, JobKindMeta>>)[kind];
  if (known) return known;
  const words = kind
    .split(/[_-]+/)
    .map((word) => word.trim())
    .filter(Boolean);
  if (words.length === 0) return { label: "Job" };
  const first = words[0];
  const capitalized = first.charAt(0).toLocaleUpperCase() + first.slice(1);
  return { label: [capitalized, ...words.slice(1)].join(" ") };
}

/**
 * Canonical episode-pipeline order, derived from the `stageOrder` indices.
 * Only kinds with a recorded job become stages; this order never invents one.
 */
export const JOB_STAGE_ORDER: readonly JobKindId[] = (
  Object.entries(JOB_KIND_META) as [JobKindId, JobKindMeta][]
)
  .filter(([, meta]) => meta.stageOrder != null)
  .sort((a, b) => (a[1].stageOrder ?? 0) - (b[1].stageOrder ?? 0))
  .map(([kind]) => kind);

/** Episode AnalysisPanel cards, in card order (a subset of enqueueable kinds). */
const ANALYSIS_PANEL_ORDER = [
  "analyze_episode",
  "detect_faces",
  "diarize_episode",
  "embed_voices",
  "transcribe",
  "detect_asd",
] as const;

export type AnalysisPanelKind = (typeof ANALYSIS_PANEL_ORDER)[number];

export interface AnalysisPanelKindEntry {
  kind: AnalysisPanelKind;
  /** Card heading: the preserved short label (`enqueueLabel`) when set. */
  label: string;
  description: string;
  icon: LucideIcon;
}

export const ANALYSIS_PANEL_KINDS: readonly AnalysisPanelKindEntry[] = ANALYSIS_PANEL_ORDER.map(
  (kind) => {
    const meta = jobKindMeta(kind);
    return {
      kind,
      label: meta.enqueueLabel ?? meta.label,
      description: meta.description ?? "",
      icon: meta.icon ?? CircleHelp,
    };
  },
);

export interface JobStatusMeta {
  label: string;
  variant: BadgeVariant;
  Icon: LucideIcon;
  spinning?: boolean;
}

/** Backend statuses plus the frontend-only chain-stage "pending". */
export type JobStatusId = "queued" | "running" | "succeeded" | "failed" | "cancelled" | "pending";

/** The five statuses the backend job row can carry. */
export type BackendJobStatus = Exclude<JobStatusId, "pending">;

export const JOB_STATUS_META: Record<JobStatusId, JobStatusMeta> = {
  queued: { label: "Queued", variant: "info", Icon: Clock },
  running: { label: "Running", variant: "warning", Icon: LoaderCircle, spinning: true },
  succeeded: { label: "Done", variant: "success", Icon: CircleCheck },
  failed: { label: "Failed", variant: "danger", Icon: CircleX },
  cancelled: { label: "Cancelled", variant: "neutral", Icon: Ban },
  pending: { label: "Pending", variant: "neutral", Icon: Clock },
};

const UNKNOWN_STATUS_META: JobStatusMeta = {
  label: "Unknown",
  variant: "neutral",
  Icon: CircleHelp,
};

/** Status presentation meta; unknown statuses render generically as "Unknown". */
export function jobStatusMeta(status: string): JobStatusMeta {
  return (
    (JOB_STATUS_META as Readonly<Record<string, JobStatusMeta>>)[status] ?? UNKNOWN_STATUS_META
  );
}
