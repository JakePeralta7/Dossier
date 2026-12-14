import type { Source } from "../api/types";

const VIDEO_SUFFIXES = [".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".mxf"];

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return "—";
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
  }
  if (minutes === 0) return `${remainder}s`;
  return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

const EPISODE_UUID =
  /^(?:\{[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})$/i;

/** Accepts the UUID spellings the API accepts: hyphenated, braced, or dashless. */
export function isEpisodeUuid(value: string): boolean {
  return EPISODE_UUID.test(value);
}

/**
 * Episode timestamp: `m:ss` under an hour (`0:10`), `h:mm:ss` at or past
 * an hour (`1:01:01`); invalid input is `—`. The one shared time helper —
 * every timeline, transcript and review surface formats through this.
 */
export function formatTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const ss = String(secs).padStart(2, "0");
  if (hours > 0) return `${hours}:${String(minutes).padStart(2, "0")}:${ss}`;
  return `${minutes}:${ss}`;
}

/** Locale date-time for an ISO value, or null when absent or invalid. */
export function formatDateTime(value: string | null | undefined): string | null {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString();
}

export function isVideoSource(source: Source): boolean {
  if (source.kind === "mic") return false;
  if (source.width != null && source.width > 0) return true;
  const lower = source.path.toLowerCase();
  return VIDEO_SUFFIXES.some((suffix) => lower.endsWith(suffix));
}

/**
 * Friendly label for a face-detection cluster (`<source key>:c<n>`):
 * `Face {n}` (backend enumerates faces from c1), with a generic fallback
 * when the cluster carries no trailing face number. Speaker clusters
 * belong to {@link speakerLabel}.
 */
export function faceLabel(cluster: string): string {
  const match = /:c(\d+)$/.exec(cluster);
  if (match) return `Face ${Number(match[1])}`;
  return "Face track";
}

export function speakerLabel(cluster: string): string {
  if (cluster.startsWith("mic:")) {
    const key = cluster.slice(4).replace(/[-_]+/g, " ").trim();
    const label = key
      .split(/\s+/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toLocaleUpperCase() + part.slice(1))
      .join(" ");
    return label || "Unknown speaker";
  }
  const generic = /^S(\d+)$/.exec(cluster);
  if (generic) return `Speaker ${Number(generic[1]) + 1}`;
  return "Unknown speaker";
}

/** Display labels for the backend job kinds (mirrors the queue registry). */
const JOB_KIND_LABELS: Readonly<Record<string, string>> = {
  analyze_episode: "Analyze episode",
  detect_faces: "Detect faces",
  diarize_episode: "Diarize episode",
  embed_voices: "Embed voices",
  embed_faces: "Embed faces",
  detect_asd: "Detect active speaker",
  detect_asd_program: "Detect active speaker (program)",
  detect_asd_others: "Detect active speaker (others)",
  backfill_asd_tracks: "Relink face tracks",
  filmcraft_build: "Build edit project",
  filmcraft_render: "Render edit stills",
  filmcraft_export: "Export edited video",
  transcribe: "Transcribe episode",
  export_labels: "Export labels",
  export_pensieve: "Export to Pensieve",
  gc_resources: "Clean up unused resources",
  gc_exports: "Clean up old exports",
  reconcile_jobs: "Repair stuck jobs",
  eval_run: "Evaluate model",
  train_voice: "Train voice model",
  train_asd: "Train active-speaker model",
};

export function jobKindLabel(kind: string): string {
  return JOB_KIND_LABELS[kind] ?? "Job";
}

const JOB_STATUS_LABELS: Readonly<Record<string, string>> = {
  queued: "Queued",
  running: "Running",
  succeeded: "Done",
  failed: "Failed",
  cancelled: "Cancelled",
};

export function jobStatusLabel(status: string): string {
  return JOB_STATUS_LABELS[status] ?? "Unknown";
}

/** Display labels for episode source kinds. */
const SOURCE_KIND_LABELS: Readonly<Record<string, string>> = {
  angle: "Angle",
  mic: "Microphone",
  mixed: "Mixed",
};

export function sourceKindLabel(kind: string): string {
  return SOURCE_KIND_LABELS[kind] ?? "Source";
}

/** The derived normalized-sum mix: owned by the microphones, never flipped. */
export function isSynthesizedMix(source: Source): boolean {
  return source.key === "program-mix" && source.path.endsWith("analysis/audio/program-mix.wav");
}

export function sourceDetail(source: Source): string {
  const audioDetail = () => {
    const channels = source.channels ?? 1;
    const channelLabel = channels === 1 ? "1 channel" : `${channels} channels`;
    return `${((source.sample_rate ?? 0) / 1000).toFixed(1)} kHz · ${channelLabel}`;
  };
  if (source.kind === "mic" && source.sample_rate) {
    return audioDetail();
  }
  if (source.width && source.height) {
    return `${source.width}×${source.height}${source.fps ? ` · ${source.fps.toFixed(2)} fps` : ""}`;
  }
  if (source.sample_rate) {
    return audioDetail();
  }
  return sourceKindLabel(source.kind);
}
