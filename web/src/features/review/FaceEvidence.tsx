import { useState } from 'react';
import { ImageOff, User } from 'lucide-react';
import { api } from '../../api/client';
import { formatTimestamp } from '../../api/format';
import type { FaceCluster, FaceTrack, Source } from '../../api/types';
import { faceClusterLabel, subjectHasFace } from './review';
import type { Subject } from './types';

export interface FaceEvidenceProps {
  subject: Subject;
  /** The draft (or filed) person the exhibit describes. */
  personId: string;
  personName: string | null;
  faceClusters: readonly FaceCluster[];
  tracks: FaceTrack[];
  sources: Source[];
}

function quality(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : '—';
}

/** A face thumbnail that swaps itself for an `ImageOff` placeholder on error. */
function FaceThumb({
  src,
  alt,
  iconSize = 20,
}: {
  src: string;
  alt: string;
  iconSize?: number;
}) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className="flex h-full w-full items-center justify-center bg-bg-muted text-fg-subtle">
        <ImageOff size={iconSize} aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      className="h-full w-full object-cover"
      onError={() => setFailed(true)}
    />
  );
}

/**
 * Read-only face half of the subject sheet. Face evidence attaches to the
 * person, separately from voice, in the Face clusters section; this exhibit
 * only shows what is already attached to the chosen person (a confirmed
 * face-cluster assignment, else their legacy face track) and never picks one.
 */
export function FaceEvidence({
  subject,
  personId,
  personName,
  faceClusters,
  tracks,
  sources,
}: FaceEvidenceProps) {
  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const trimmedPersonId = personId.trim();
  const attachedCluster =
    faceClusters.find(
      (cluster) => cluster.confirmed && cluster.person_id === trimmedPersonId,
    ) ?? null;
  const legacyTrackId =
    trimmedPersonId && trimmedPersonId === (subject.personId ?? '')
      ? (subject.faceTrackId ?? '')
      : '';
  const displayTrackId = attachedCluster
    ? attachedCluster.representative_track_id
    : legacyTrackId;
  const displayTrack =
    tracks.find((track) => track.id === displayTrackId) ?? null;
  const displayAngle = displayTrack
    ? (sourceById.get(displayTrack.source_id)?.key ?? 'Unknown camera')
    : null;
  const hasFace = Boolean(
    attachedCluster ||
      legacyTrackId ||
      (trimmedPersonId &&
        trimmedPersonId === (subject.personId ?? '') &&
        subjectHasFace(subject)),
  );
  const who = personName ?? 'this person';

  return (
    <div className="flex flex-wrap items-start gap-4">
      <div className="photo-mount h-40 w-32 shrink-0">
        {displayTrackId ? (
          <FaceThumb
            key={displayTrackId}
            src={api.faceThumbUrl(displayTrackId)}
            alt={`Face attached to ${who}`}
            iconSize={28}
          />
        ) : (
          <div className="case-silhouette flex h-full w-full flex-col items-center justify-center gap-2 px-3">
            <User size={32} aria-hidden="true" />
            <span className="case-redaction w-full" aria-hidden="true" />
            <span className="sr-only">No face attached</span>
          </div>
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        {hasFace ? (
          <>
            <p className="text-sm font-medium text-fg">Face attached to {who}</p>
            <p className="case-meta">
              {attachedCluster
                ? `Face cluster ${faceClusterLabel(attachedCluster.key)}`
                : 'Legacy face track'}
              {displayTrack
                ? ` · ${displayAngle ?? 'Unknown camera'} · start ${formatTimestamp(displayTrack.start_s)} · quality ${quality(displayTrack.quality)}`
                : ''}
            </p>
            <p className="text-xs text-fg-muted">
              Managed in the Face clusters section; the voice stamp does not
              change it.
            </p>
          </>
        ) : trimmedPersonId ? (
          <>
            <p className="text-sm font-medium text-fg">
              No face attached to {who}
            </p>
            <p className="text-sm text-fg-muted">
              Assign one in the Face clusters section. Stamping voice is still
              possible without it.
            </p>
          </>
        ) : (
          <p className="text-sm text-fg-muted">
            No person chosen yet. Their attached face, if any, shows here.
          </p>
        )}
      </div>
    </div>
  );
}
