import { useState } from 'react';
import { ImageOff, User, X } from 'lucide-react';
import { Button } from '@ui';
import { api } from '../../api/client';
import type { FaceTrack, Source } from '../../api/types';
import { faceCandidates } from './review';
import type { FaceCandidate, ReviewDraft, Subject } from './types';

/** Candidates shown before the contact sheet is expanded. */
const INITIAL_CANDIDATES = 12;

export interface FaceEvidenceProps {
  subject: Subject;
  draft: ReviewDraft;
  tracks: FaceTrack[];
  sources: Source[];
  onFaceChange: (trackId: string) => void;
}

/**
 * The collapsed contact sheet, capped at `INITIAL_CANDIDATES` but always
 * keeping the assigned candidate on screen so its selected ring stays visible.
 */
function visibleCandidates(
  all: FaceCandidate[],
  assignedTrackId: string | null,
  expanded: boolean,
): FaceCandidate[] {
  if (expanded || all.length <= INITIAL_CANDIDATES) return all;
  const head = all.slice(0, INITIAL_CANDIDATES);
  if (!assignedTrackId || head.some((candidate) => candidate.trackId === assignedTrackId)) {
    return head;
  }
  const assigned = all.find((candidate) => candidate.trackId === assignedTrackId);
  return assigned ? [...all.slice(0, INITIAL_CANDIDATES - 1), assigned] : head;
}

function timestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const mm = String(minutes).padStart(2, '0');
  const ss = String(secs).padStart(2, '0');
  return hours > 0 ? `${hours}:${mm}:${ss}` : `${minutes}:${ss}`;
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

/** The candidate shape for a track that `faceCandidates` did not return. */
function candidateForTrack(
  track: FaceTrack,
  sourceById: Map<string, Source>,
): FaceCandidate {
  return {
    trackId: track.id,
    cluster: track.cluster,
    angleKey: sourceById.get(track.source_id)?.key ?? track.source_id,
    startS: track.start_s,
    endS: track.end_s,
    quality: track.quality,
    thumbUrl: api.faceThumbUrl(track.id),
  };
}

/**
 * Face half of the subject sheet: the mounted exhibit portrait plus a contact
 * sheet of the best face track per cluster. It only edits the review draft;
 * persisting the choice belongs to the stamp action.
 */
export function FaceEvidence({
  subject,
  draft,
  tracks,
  sources,
  onFaceChange,
}: FaceEvidenceProps) {
  const [expanded, setExpanded] = useState(false);

  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const assignedTrackId = draft.faceTrackId;
  const assignedTrack = tracks.find((track) => track.id === assignedTrackId) ?? null;
  const assignedAngle = assignedTrack
    ? (sourceById.get(assignedTrack.source_id)?.key ?? assignedTrack.source_id)
    : null;

  const baseCandidates = faceCandidates(tracks, sources);
  // A persisted assignment may not be its cluster's best track; keep it on the
  // sheet so the selected ring has a tile to live on.
  const candidates =
    assignedTrack && !baseCandidates.some((candidate) => candidate.trackId === assignedTrack.id)
      ? [...baseCandidates, candidateForTrack(assignedTrack, sourceById)].sort(
          (left, right) => right.quality - left.quality,
        )
      : baseCandidates;
  const visible = visibleCandidates(candidates, assignedTrackId, expanded);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start gap-4">
        <div className="photo-mount h-40 w-32 shrink-0">
          {assignedTrackId ? (
            <FaceThumb
              key={assignedTrackId}
              src={api.faceThumbUrl(assignedTrackId)}
              alt={`Assigned face exhibit for ${subject.code}`}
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
          {assignedTrackId ? (
            <>
              <p className="text-sm font-medium text-fg">Assigned face</p>
              <p className="case-meta">
                {assignedAngle ?? 'unknown angle'} · start{' '}
                {timestamp(assignedTrack?.start_s ?? Number.NaN)} · quality{' '}
                {quality(assignedTrack?.quality ?? Number.NaN)}
              </p>
              <Button
                variant="ghost"
                size="xs"
                onClick={() => onFaceChange('')}
                startIcon={<X size={14} />}
              >
                Remove from draft
              </Button>
            </>
          ) : (
            <p className="text-sm text-fg-muted">
              No face attached. Pick a candidate from the contact sheet to mount one.
            </p>
          )}
        </div>
      </div>

      <div className="space-y-2 border-t border-border pt-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="case-meta">
            Contact sheet · {candidates.length}{' '}
            {candidates.length === 1 ? 'candidate' : 'candidates'}
          </p>
          {candidates.length > INITIAL_CANDIDATES ? (
            <Button
              variant="ghost"
              size="xs"
              aria-expanded={expanded}
              aria-controls="face-candidate-grid"
              onClick={() => setExpanded((current) => !current)}
            >
              {expanded ? 'Show fewer' : `Show all ${candidates.length}`}
            </Button>
          ) : null}
        </div>

        {candidates.length === 0 ? (
          <p className="text-sm text-fg-muted">No face tracks on file for this episode.</p>
        ) : (
          <div
            id="face-candidate-grid"
            role="group"
            aria-label="Face candidates"
            className="grid grid-cols-3 gap-2 sm:grid-cols-4"
          >
            {visible.map((candidate) => {
              const selected = candidate.trackId === assignedTrackId;
              return (
                <button
                  key={candidate.trackId}
                  type="button"
                  aria-pressed={selected}
                  title={`${candidate.angleKey} · ${timestamp(candidate.startS)} · quality ${quality(candidate.quality)}`}
                  onClick={() => onFaceChange(candidate.trackId)}
                  className="case-face-candidate focus-ring overflow-hidden text-left"
                >
                  <span className="block aspect-square overflow-hidden bg-bg-muted">
                    <FaceThumb src={candidate.thumbUrl} alt="" />
                  </span>
                  <span className="block space-y-0.5 p-2">
                    <span className="case-meta block break-words">
                      {candidate.angleKey}
                    </span>
                    <span className="block text-xs text-fg-muted">
                      {timestamp(candidate.startS)}
                    </span>
                    <span className="case-meta block">Q {quality(candidate.quality)}</span>
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
