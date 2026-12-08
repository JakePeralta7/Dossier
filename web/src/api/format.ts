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
