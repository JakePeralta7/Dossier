import { useState } from 'react';
import { ImageOff, ScanFace } from 'lucide-react';
import { api } from '../../api/client';
import type { FaceTrack, Source } from '../../api/types';
import { Card, CardBody, CardHeader, EmptyState, cn } from '@ui';

export interface FaceGalleryProps {
  tracks: FaceTrack[];
  sources: Source[];
  selectedSourceId: string;
  onSelect: (track: FaceTrack) => void;
}

export function FaceGallery({
  tracks,
  sources,
  selectedSourceId,
  onSelect,
}: FaceGalleryProps) {
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const visible = tracks
    .filter((track) => track.source_id === selectedSourceId)
    .sort((left, right) => left.start_s - right.start_s);

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Face gallery"
        description="Thumbnails are written by the CPU detection job; a missing file is shown as a placeholder."
      />
      <CardBody>
        {visible.length === 0 ? (
          <EmptyState
            title="No face tracks"
            description="Run Detect faces to cluster this angle's faces."
            icon={<ScanFace size={26} />}
          />
        ) : (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {visible.map((track) => (
              <button
                key={track.id}
                type="button"
                onClick={() => onSelect(track)}
                className={cn(
                  'group overflow-hidden rounded-lg border border-border bg-bg-inset text-left transition-colors hover:border-accent-500',
                )}
              >
                <div className="aspect-square w-full bg-bg-muted">
                  {failed[track.id] ? (
                    <div className="flex h-full items-center justify-center text-fg-subtle">
                      <ImageOff size={22} />
                    </div>
                  ) : (
                    <img
                      src={api.faceThumbUrl(track.id)}
                      alt={`Face cluster ${track.cluster}`}
                      loading="lazy"
                      className="h-full w-full object-cover"
                      onError={() =>
                        setFailed((current) => ({ ...current, [track.id]: true }))
                      }
                    />
                  )}
                </div>
                <div className="space-y-0.5 p-2">
                  <p className="truncate text-xs font-medium text-fg">{track.cluster}</p>
                  <p className="text-[11px] text-fg-muted">
                    {formatTime(track.start_s)}–{formatTime(track.end_s)} ·{' '}
                    {sourceById.get(track.source_id)?.key ?? 'angle'}
                  </p>
                </div>
              </button>
            ))}
          </div>
        )}
      </CardBody>
    </Card>
  );
}

function formatTime(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const remainder = total % 60;
  return `${minutes}:${String(remainder).padStart(2, '0')}`;
}
