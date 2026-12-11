import { formatDuration } from '../../api/format';
import type { Resource, ResourceKind } from '../../api/types';

export interface ResourceKindOption {
  id: ResourceKind;
  label: string;
  /** Extensions the server accepts for this kind (mirrors its allowlist). */
  accept: string[];
}

/** The four catalog kinds, in display order. */
export const RESOURCE_KINDS: readonly ResourceKindOption[] = [
  { id: 'font', label: 'Font', accept: ['.ttf', '.otf', '.ttc'] },
  {
    id: 'end_card',
    label: 'End card',
    accept: ['.png', '.jpg', '.jpeg', '.webp', '.mp4', '.mov', '.webm'],
  },
  { id: 'brand', label: 'Brand image', accept: ['.png', '.jpg', '.jpeg', '.webp'] },
  {
    id: 'sfx',
    label: 'SFX',
    accept: ['.wav', '.flac', '.mp3', '.ogg', '.m4a', '.aif', '.aiff', '.opus'],
  },
];

export const ALL_RESOURCE_ACCEPT = [
  ...new Set(RESOURCE_KINDS.flatMap((kind) => kind.accept)),
].join(',');

export function kindOption(kind: string): ResourceKindOption | undefined {
  return RESOURCE_KINDS.find((option) => option.id === kind);
}

export function kindLabel(kind: string): string {
  return kindOption(kind)?.label ?? 'Resource';
}

export function acceptForKind(kind: string): string {
  return kindOption(kind)?.accept.join(',') ?? ALL_RESOURCE_ACCEPT;
}

/** Friendly hint for the file picker, e.g. "TTF, OTF or TTC files." */
export function acceptHintForKind(kind: string): string {
  const option = kindOption(kind);
  if (!option) return 'Supported files only.';
  const names = option.accept.map((extension) => extension.slice(1).toUpperCase());
  if (names.length === 1) return `${names[0]} files.`;
  return `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]} files.`;
}

function extensionOf(filename: string): string {
  const index = filename.lastIndexOf('.');
  return index === -1 ? '' : filename.slice(index).toLowerCase();
}

/**
 * Guess the kind of a dropped file from its extension. Image formats are
 * shared by end cards and brand assets, so the currently selected kind wins
 * when it accepts the file; otherwise the file opens the dialog unchanged and
 * the user can pick the kind.
 */
export function inferKind(filename: string, fallback: ResourceKind): ResourceKind {
  const extension = extensionOf(filename);
  const owner = RESOURCE_KINDS.find((kind) => kind.accept.includes(extension));
  if (!owner) return fallback;
  const fallbackOption = kindOption(fallback);
  if (fallbackOption?.accept.includes(extension)) return fallback;
  return owner.id;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}

export type MediaFamily = 'font' | 'image' | 'video' | 'audio' | 'other';

export function mediaFamily(mime: string): MediaFamily {
  if (mime.startsWith('font/')) return 'font';
  if (mime.startsWith('image/')) return 'image';
  if (mime.startsWith('video/')) return 'video';
  if (mime.startsWith('audio/')) return 'audio';
  return 'other';
}

function stringValue(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value : null;
}

/** Kind-specific metadata lines shown on a card (font family, duration, dimensions…). */
export function resourceFacts(resource: Resource): string[] {
  const metadata = resource.metadata ?? {};
  const facts: string[] = [];

  const family = stringValue(metadata.family);
  const subfamily = stringValue(metadata.subfamily);
  if (family) facts.push(subfamily ? `${family} · ${subfamily}` : family);

  if (typeof metadata.width === 'number' && typeof metadata.height === 'number') {
    facts.push(`${metadata.width}×${metadata.height}`);
  }
  if (typeof metadata.duration_s === 'number' && metadata.duration_s > 0) {
    facts.push(formatDuration(metadata.duration_s));
  }
  if (typeof metadata.sample_rate === 'number' && metadata.sample_rate > 0) {
    facts.push(`${(metadata.sample_rate / 1000).toFixed(1)} kHz`);
  }
  if (typeof metadata.channels === 'number') {
    facts.push(
      metadata.channels === 1 ? '1 channel' : `${metadata.channels} channels`,
    );
  }
  const attribution = stringValue(metadata.attribution);
  if (attribution) facts.push(`by ${attribution}`);
  const license = stringValue(metadata.license);
  if (license) facts.push(license);
  if (Array.isArray(metadata.tags)) {
    const tags = metadata.tags.filter((tag): tag is string => typeof tag === 'string');
    if (tags.length > 0) facts.push(tags.join(', '));
  }
  return facts;
}
