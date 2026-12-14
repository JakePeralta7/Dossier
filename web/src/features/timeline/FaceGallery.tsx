import { Card, CardBody, CardHeader, cn, EmptyState, Loading } from "@ui";
import { ImageOff, ScanFace } from "lucide-react";
import { useState } from "react";
import { api } from "../../api/client";
import { faceLabel, formatTimestamp } from "../../api/format";
import type { FaceTrack } from "../../api/types";
import { useDelayedLoading } from "../../components/useDelayedLoading";

export interface FaceGalleryProps {
  tracks: FaceTrack[];
  selectedSourceId: string;
  onSelect: (track: FaceTrack) => void;
  /** Tracks are still fetching: delayed spinner, never the empty state. */
  loading?: boolean;
}

export function FaceGallery({
  tracks,
  selectedSourceId,
  onSelect,
  loading = false,
}: FaceGalleryProps) {
  const showSpinner = useDelayedLoading(loading);
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  const visible = tracks
    .filter((track) => track.source_id === selectedSourceId)
    .sort((left, right) => left.start_s - right.start_s);

  return (
    <Card variant="bordered" padding="none">
      <CardHeader title="Face gallery" description="Faces found for the selected angle." />
      <CardBody>
        <div aria-busy={loading || undefined}>
          {showSpinner ? (
            <Loading label="Loading face gallery…" />
          ) : visible.length === 0 ? (
            loading ? null : (
              <EmptyState
                title="No face tracks"
                description="No faces were found for the selected source."
                icon={<ScanFace size={26} />}
              />
            )
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
              {visible.map((track) => (
                <button
                  key={track.id}
                  type="button"
                  onClick={() => onSelect(track)}
                  className={cn(
                    "focus-ring group overflow-hidden rounded-lg border border-border bg-bg-inset text-left transition-colors hover:border-accent-500",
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
                        alt=""
                        loading="lazy"
                        className="h-full w-full object-cover"
                        onError={() => setFailed((current) => ({ ...current, [track.id]: true }))}
                      />
                    )}
                  </div>
                  <div className="space-y-0.5 p-2">
                    <p className="truncate text-xs font-medium text-fg">
                      {faceLabel(track.cluster)}
                    </p>
                    <p className="text-caption text-fg-muted">
                      {formatTimestamp(track.start_s)}–{formatTimestamp(track.end_s)}
                    </p>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      </CardBody>
    </Card>
  );
}
