import { Badge, Card, CardBody, CardHeader } from "@ui";
import { formatDuration, formatTimestamp } from "../../api/format";
import type {
  FaceCluster,
  FaceTrack,
  IdentitySuggestions,
  Person,
  Source,
  Voiceprint,
} from "../../api/types";
import { FaceEvidence } from "./FaceEvidence";
import { IdentityPanel } from "./IdentityPanel";
import {
  draftStatusFor,
  matchMethodLabel,
  matchStrengthLabel,
  micSourceFor,
  subjectMicLabel,
} from "./review";
import { StampAction } from "./StampAction";
import type { ReviewDraft, Subject } from "./types";
import { VoiceEvidence } from "./VoiceEvidence";

export interface SubjectSheetProps {
  subject: Subject;
  draft: ReviewDraft;
  dirty: boolean;
  people: Person[];
  showId: string;
  tracks: FaceTrack[];
  faceClusters: readonly FaceCluster[];
  faceReady: boolean;
  sources: Source[];
  episodeId: string;
  episodeDurationS: number;
  voiceprints: Voiceprint[] | undefined;
  voiceOnFile: boolean;
  canEnroll: boolean;
  suggestions: IdentitySuggestions | null;
  suggestionsUnavailable: boolean;
  suggestionsDismissed: boolean;
  saving: boolean;
  stampError: string | null;
  onPersonChange: (personId: string) => void;
  onPeopleChange: (people: Person[]) => void;
  onDismissSuggestions: () => void;
  onOpenMerge: () => void;
  onOpenSplit: () => void;
  onStamp: () => void;
  onWithdraw: () => void;
  onVoiceprintsChange: (personId: string, prints: Voiceprint[]) => void;
}

function metric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

/**
 * The subject's file page: the live face and voice exhibits, the identity and
 * stamp panel, and the evidence ledger.
 */
export function SubjectSheet({
  subject,
  draft,
  dirty,
  people,
  showId,
  tracks,
  faceClusters,
  faceReady,
  sources,
  episodeId,
  episodeDurationS,
  voiceprints,
  voiceOnFile,
  canEnroll,
  suggestions,
  suggestionsUnavailable,
  suggestionsDismissed,
  saving,
  stampError,
  onPersonChange,
  onPeopleChange,
  onDismissSuggestions,
  onOpenMerge,
  onOpenSplit,
  onStamp,
  onWithdraw,
  onVoiceprintsChange,
}: SubjectSheetProps) {
  const micSource = micSourceFor(sources, subject.cluster);
  const strength = matchStrengthLabel(subject.score, subject.margin);
  const methodLabel = matchMethodLabel(subject.method);
  const status = draftStatusFor(subject, draft.personId, dirty);
  const micLabel = subjectMicLabel(subject);
  const draftPersonId = draft.personId.trim();
  const exhibitPersonName = draftPersonId
    ? (people.find((person) => person.id === draftPersonId)?.name ??
      (draftPersonId === (subject.personId ?? "") ? subject.personName : null))
    : null;

  return (
    <section className="case-sheet" aria-label={`${subject.code} case file`}>
      <header className="case-sheet-header flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="case-meta">{subject.code}</p>
          <h2 className="mt-1 flex items-center gap-2 text-section-title text-fg">
            {micLabel ? (
              <span className="truncate">{micLabel}</span>
            ) : subject.personName ? (
              <span className="truncate">{subject.personName}</span>
            ) : (
              <>
                <span className="sr-only">Unidentified subject</span>
                <span className="case-redaction" aria-hidden="true" />
              </>
            )}
          </h2>
          {micLabel && subject.personName ? (
            <p className="mt-1 text-sm text-fg">{subject.personName}</p>
          ) : null}
          <p className="case-meta mt-1">
            First heard {formatTimestamp(subject.firstS)} · last heard{" "}
            {formatTimestamp(subject.lastS)} · airtime {formatDuration(subject.durationS)}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {micLabel ? <Badge variant="info">Dedicated mic</Badge> : null}
          <Badge variant={status.variant}>{status.label}</Badge>
        </div>
      </header>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Face exhibit" />
          <CardBody>
            <FaceEvidence
              key={subject.cluster}
              subject={subject}
              personId={draftPersonId}
              personName={exhibitPersonName}
              faceClusters={faceClusters}
              tracks={tracks}
              sources={sources}
            />
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader title="Voice exhibit" description="Playback and voiceprint status." />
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
          <CardHeader title="Identity & stamp" />
          <CardBody>
            <div className="grid gap-6 lg:grid-cols-2">
              <IdentityPanel
                subject={subject}
                draft={draft}
                dirty={dirty}
                people={people}
                showId={showId}
                suggestions={suggestions}
                suggestionsUnavailable={suggestionsUnavailable}
                suggestionsDismissed={suggestionsDismissed}
                onPersonChange={onPersonChange}
                onPeopleChange={onPeopleChange}
                onDismiss={onDismissSuggestions}
                onOpenMerge={onOpenMerge}
                onOpenSplit={onOpenSplit}
              />
              <div className="lg:border-l lg:border-border lg:pl-6">
                <StampAction
                  key={subject.cluster}
                  subject={subject}
                  draft={draft}
                  dirty={dirty}
                  voiceOnFile={voiceOnFile}
                  canEnroll={canEnroll}
                  faceReady={faceReady}
                  saving={saving}
                  error={stampError}
                  onStamp={onStamp}
                  onWithdraw={onWithdraw}
                />
              </div>
            </div>
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none" className="lg:col-span-2">
          <CardHeader title="Evidence ledger" />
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
                <dt className="case-meta">Match strength</dt>
                <dd className="min-w-0 break-words">{strength ?? "No score recorded"}</dd>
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
                <dd className="min-w-0 break-words">{methodLabel ?? "none"}</dd>
              </div>
              <div>
                <dt className="case-meta">Confirmation</dt>
                <dd>{subject.confirmed ? "Confirmed" : "Not confirmed"}</dd>
              </div>
            </dl>
          </CardBody>
        </Card>
      </div>
    </section>
  );
}
