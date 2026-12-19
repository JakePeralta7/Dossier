import type { Source } from "../api/types";
import {
  JOB_KIND_META,
  JOB_STATUS_META,
  type JobKindMeta,
  type JobStatusMeta,
} from "../core/jobKinds";

const BYTE_SUFFIXES = ["B", "KB", "MB", "GB", "TB", "PB"] as const;

/**
 * Byte count in binary units (1024), matching file managers, the resource
 * catalog and the upload caps. One decimal below ten units, whole units
 * above, and "?" for invalid input. The ONE byte formatter: feature copies
 * must not re-implement it.
 */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "?";
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < BYTE_SUFFIXES.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const text = value >= 10 || Number.isInteger(value) ? value.toFixed(0) : value.toFixed(1);
  return `${text} ${BYTE_SUFFIXES[unit]}`;
}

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

/** Display label for a backend job kind; presentation meta lives in the jobs registry. */
export function jobKindLabel(kind: string): string {
  return (JOB_KIND_META as Readonly<Record<string, JobKindMeta>>)[kind]?.label ?? "Job";
}

/** Display label for a job status; presentation meta lives in the jobs registry. */
export function jobStatusLabel(status: string): string {
  return (JOB_STATUS_META as Readonly<Record<string, JobStatusMeta>>)[status]?.label ?? "Unknown";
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
