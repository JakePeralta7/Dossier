import type { Source } from '../api/types';

const VIDEO_SUFFIXES = ['.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.mts', '.mxf'];

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return '—';
  const total = Math.round(seconds);
  const minutes = Math.floor(total / 60);
  const remainder = total % 60;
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
    return key
      .split(/\s+/)
      .map((part) => part.charAt(0).toLocaleUpperCase() + part.slice(1))
      .join(' ');
  }
  const generic = /^S(\d+)$/.exec(cluster);
  if (generic) return `Speaker ${Number(generic[1]) + 1}`;
  return cluster;
}

export function sourceDetail(source: Source): string {
  if (source.kind === 'mic' && source.sample_rate) {
    const stream = source.stream_index != null ? ` · stream ${source.stream_index}` : '';
    return `${(source.sample_rate / 1000).toFixed(1)} kHz · ${source.channels ?? 1} ch${stream}`;
  }
  if (source.width && source.height) {
    return `${source.width}×${source.height}${source.fps ? ` · ${source.fps.toFixed(2)} fps` : ''}`;
  }
  if (source.sample_rate) {
    return `${(source.sample_rate / 1000).toFixed(1)} kHz · ${source.channels ?? 1} ch`;
  }
  return source.kind;
}
