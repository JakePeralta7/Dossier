import { ScanFace } from 'lucide-react';
import {
  Badge,
  Card,
  CardBody,
  CardHeader,
  type BadgeVariant,
} from '@ui';
import { formatDuration, speakerLabel } from '../../api/format';
import type { FaceTrack, Source, Voiceprint } from '../../api/types';
import { clearance, clearedSubject, micSourceFor } from './review';
import { FaceEvidence } from './FaceEvidence';
import { VoiceEvidence } from './VoiceEvidence';
import type { ReviewDraft, Subject } from './types';

export interface SubjectSheetProps {
  subject: Subject;
  draft: ReviewDraft;
  tracks: FaceTrack[];
  sources: Source[];
  episodeId: string;
  episodeDurationS: number;
  voiceprints: Voiceprint[] | undefined;
  voiceOnFile: boolean;
  onFaceChange: (trackId: string) => void;
  onVoiceprintsChange: (personId: string, prints: Voiceprint[]) => void;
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

/**
 * The subject's file page. The face and voice exhibits are live; the
 * identity/stamp panel is a placeholder bay filled by Task 7, and the ledger
 * already reports everything the data layer knows.
 */
export function SubjectSheet({
  subject,
  draft,
  tracks,
  sources,
  episodeId,
  episodeDurationS,
  voiceprints,
  voiceOnFile,
  onFaceChange,
  onVoiceprintsChange,
}: SubjectSheetProps) {
  const micSource = micSourceFor(sources, subject.cluster);
  const gate = clearance(draft, voiceOnFile);
  const status = statusFor(clearedSubject(subject), draft.personId.trim().length > 0);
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
            <FaceEvidence
              key={subject.cluster}
              subject={subject}
              draft={draft}
              tracks={tracks}
              sources={sources}
              onFaceChange={onFaceChange}
            />
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader title="Voice exhibit" description="Voiceprint comparison and playback." />
          <CardBody>
            <VoiceEvidence
              subjectCode={subject.code}
              personId={draft.personId}
              episodeId={episodeId}
              cluster={subject.cluster}
              turns={subject.turns}
              speakingS={subject.durationS}
              episodeDurationS={episodeDurationS}
              micSource={micSource}
              voiceprints={voiceprints}
              onVoiceprintsChange={onVoiceprintsChange}
            />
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
