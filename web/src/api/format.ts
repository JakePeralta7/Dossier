import type { Source } from '../api/types';

const VIDEO_SUFFIXES = ['.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.mts', '.mxf'];

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return '—';
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`;
  }
  if (minutes === 0) return `${remainder}s`;
  return `${minutes}:${String(remainder).padStart(2, '0')}`;
}

const EPISODE_UUID =
  /^(?:\{[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})$/i;

/** Accepts the UUID spellings the API accepts: hyphenated, braced, or dashless. */
export function isEpisodeUuid(value: string): boolean {
  return EPISODE_UUID.test(value);
}

/** Episode time as `mm:ss` (minutes keep counting past an hour); invalid input is `--:--`. */
export function formatClock(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '--:--';
  const total = Math.floor(seconds);
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
}

/** Locale date-time for an ISO value, or null when absent or invalid. */
export function formatDateTime(value: string | null | undefined): string | null {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString();
}

export function isVideoSource(source: Source): boolean {
  if (source.kind === 'mic') return false;
  if (source.width != null && source.width > 0) return true;
  const lower = source.path.toLowerCase();
  return VIDEO_SUFFIXES.some((suffix) => lower.endsWith(suffix));
}

export function speakerLabel(cluster: string): string {
  if (cluster.startsWith('mic:')) {
    const key = cluster.slice(4).replace(/[-_]+/g, ' ').trim();
    const label = key
      .split(/\s+/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toLocaleUpperCase() + part.slice(1))
      .join(' ');
    return label || 'Unknown speaker';
  }
  const generic = /^S(\d+)$/.exec(cluster);
  if (generic) return `Speaker ${Number(generic[1]) + 1}`;
  return 'Unknown speaker';
}

/** Display labels for the backend job kinds (mirrors the queue registry). */
const JOB_KIND_LABELS: Readonly<Record<string, string>> = {
  analyze_episode: 'Analyze episode',
  detect_faces: 'Detect faces',
  diarize_episode: 'Diarize episode',
  embed_voices: 'Embed voices',
  embed_faces: 'Embed faces',
  detect_asd: 'Detect active speaker',
  backfill_asd_tracks: 'Relink face tracks',
  filmcraft_build: 'Build edit project',
  filmcraft_render: 'Render edit stills',
  filmcraft_export: 'Export edited video',
  filmcraft_proxy: 'Prepare editor proxies',
  transcribe: 'Transcribe episode',
  export_labels: 'Export labels',
  export_pensieve: 'Export to Pensieve',
  gc_resources: 'Clean up unused resources',
  gc_exports: 'Clean up old exports',
  reconcile_jobs: 'Repair stuck jobs',
  eval_run: 'Evaluate model',
  train_voice: 'Train voice model',
  train_asd: 'Train active-speaker model',
};

export function jobKindLabel(kind: string): string {
  return JOB_KIND_LABELS[kind] ?? 'Job';
}

const JOB_STATUS_LABELS: Readonly<Record<string, string>> = {
  queued: 'Queued',
  running: 'Running',
  succeeded: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

export function jobStatusLabel(status: string): string {
  return JOB_STATUS_LABELS[status] ?? 'Unknown';
}

/** Display labels for episode source kinds. */
const SOURCE_KIND_LABELS: Readonly<Record<string, string>> = {
  angle: 'Angle',
  mic: 'Microphone',
  mixed: 'Mixed',
};

export function sourceKindLabel(kind: string): string {
  return SOURCE_KIND_LABELS[kind] ?? 'Source';
}

export function sourceDetail(source: Source): string {
  if (source.kind === 'mic' && source.sample_rate) {
    return `${(source.sample_rate / 1000).toFixed(1)} kHz · ${source.channels ?? 1} ch`;
  }
  if (source.width && source.height) {
    return `${source.width}×${source.height}${source.fps ? ` · ${source.fps.toFixed(2)} fps` : ''}`;
  }
  if (source.sample_rate) {
    return `${(source.sample_rate / 1000).toFixed(1)} kHz · ${source.channels ?? 1} ch`;
  }
  return sourceKindLabel(source.kind);
}
