import { useState } from 'react';
import { Mic, ScanFace, User } from 'lucide-react';
import {
  Badge,
  Card,
  CardBody,
  CardHeader,
  type BadgeVariant,
} from '@ui';
import { api } from '../../api/client';
import { formatDuration, speakerLabel } from '../../api/format';
import type { FaceTrack } from '../../api/types';
import { clearance, clearedSubject } from './review';
import type { ReviewDraft, Subject } from './types';

export interface SubjectSheetProps {
  subject: Subject;
  draft: ReviewDraft;
  tracks: FaceTrack[];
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

function metric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : '—';
}

function statusFor(cleared: boolean, identified: boolean): { label: string; variant: BadgeVariant } {
  if (cleared) return { label: 'Cleared', variant: 'success' };
  if (identified) return { label: 'Identified', variant: 'warning' };
  return { label: 'Unreviewed', variant: 'neutral' };
}

function FacePhoto({ trackId, label }: { trackId: string; label: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <div className="case-silhouette flex h-full w-full items-center justify-center">
        <User size={28} aria-hidden="true" />
      </div>
    );
  }
  return (
    <img
      src={api.faceThumbUrl(trackId)}
      alt={`Face exhibit for ${label}`}
      className="h-full w-full object-cover"
      onError={() => setFailed(true)}
    />
  );
}

/**
 * The subject's file page. This task lays out the shell only: the face, voice
 * and identity/stamp panels are placeholder bays filled by Tasks 5–7, and the
 * ledger already reports everything the data layer knows.
 */
export function SubjectSheet({ subject, draft, tracks }: SubjectSheetProps) {
  const gate = clearance(draft, subject.voiceprint);
  const status = statusFor(clearedSubject(subject), draft.personId.trim().length > 0);
  const faceTrackId = draft.faceTrackId || subject.faceTrackId;
  const faceTrack = tracks.find((track) => track.id === faceTrackId) ?? null;
  const gateLine = [
    `Identity ${gate.identity ? 'ready' : 'pending'}`,
    `Face ${gate.face ? 'ready' : 'pending'}`,
    `Voice ${gate.voice ? 'ready' : 'pending'}`,
  ].join(' · ');

  return (
    <section className="case-sheet" aria-label={`${subject.code} case file`}>
      <header className="case-sheet-header flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="case-meta">
            {subject.code} · {subject.cluster}
          </p>
          <h2 className="mt-1 flex items-center gap-2 text-section-title text-fg">
            {subject.personName ? (
              <span className="truncate">{subject.personName}</span>
            ) : (
              <>
                <span className="sr-only">Unidentified subject</span>
                <span className="case-redaction" aria-hidden="true" />
              </>
            )}
          </h2>
          <p className="case-meta mt-1">
            First heard {timestamp(subject.firstS)} · last heard {timestamp(subject.lastS)} · airtime{' '}
            {formatDuration(subject.durationS)}
          </p>
        </div>
        <Badge variant={status.variant}>{status.label}</Badge>
      </header>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Face exhibit" description="Photo line-up and track selection." />
          <CardBody>
            <div className="flex flex-wrap items-start gap-4">
              <div className="photo-mount h-28 w-24 shrink-0">
                {faceTrack ? (
                  <FacePhoto key={faceTrack.id} trackId={faceTrack.id} label={subject.code} />
                ) : (
                  <div className="case-silhouette flex h-full w-full items-center justify-center">
                    <User size={28} aria-hidden="true" />
                  </div>
                )}
              </div>
              <div className="min-w-0 flex-1 space-y-1">
                <p className="text-sm text-fg-muted">The face evidence panel mounts here.</p>
                <p className="case-meta">
                  {tracks.length} face track(s) on file · Task 5
                </p>
              </div>
            </div>
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader title="Voice exhibit" description="Voiceprint comparison and playback." />
          <CardBody>
            <div className="case-exhibit flex flex-col items-center gap-2 px-4 py-6 text-center">
              <Mic size={24} className="text-fg-subtle" aria-hidden="true" />
              <p className="text-sm text-fg-muted">The voice evidence panel mounts here.</p>
              <p className="case-meta">
                {subject.voiceprint ? 'Voiceprint on file' : 'No voiceprint on file'} · Task 6
              </p>
            </div>
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none" className="lg:col-span-2">
          <CardHeader
            title="Identity & stamp"
            description="Assign the person, then stamp the file."
          />
          <CardBody>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <p className="flex items-center gap-2 text-sm text-fg-muted">
                  <ScanFace size={16} aria-hidden="true" />
                  The identity panel and stamp action mount here.
                </p>
                <p className="case-meta">{gateLine} · Task 7</p>
              </div>
              <span className="case-stamp">{clearedSubject(subject) ? 'cleared' : 'unstamped'}</span>
            </div>
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none" className="lg:col-span-2">
          <CardHeader
            title="Evidence ledger"
            description="What the clustering and matching recorded for this subject."
          />
          <CardBody>
            <dl className="case-ledger grid gap-x-8 sm:grid-cols-2">
              <div>
                <dt className="case-meta">Turn count</dt>
                <dd>{subject.turnCount}</dd>
              </div>
              <div>
                <dt className="case-meta">Speaking time</dt>
                <dd>{formatDuration(subject.durationS)}</dd>
              </div>
              <div>
                <dt className="case-meta">First heard</dt>
                <dd>{timestamp(subject.firstS)}</dd>
              </div>
              <div>
                <dt className="case-meta">Last heard</dt>
                <dd>{timestamp(subject.lastS)}</dd>
              </div>
              <div>
                <dt className="case-meta">Score</dt>
                <dd>{metric(subject.score)}</dd>
              </div>
              <div>
                <dt className="case-meta">Margin</dt>
                <dd>{metric(subject.margin)}</dd>
              </div>
              <div>
                <dt className="case-meta">Method</dt>
                <dd>{subject.method || 'none'}</dd>
              </div>
              <div>
                <dt className="case-meta">Microphone</dt>
                <dd>{subject.micSourceId ? speakerLabel(subject.cluster) : 'Mixed'}</dd>
              </div>
            </dl>
          </CardBody>
        </Card>
      </div>
    </section>
  );
}
