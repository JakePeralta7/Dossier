import { useRef } from 'react';
import { Check, Clock3, X } from 'lucide-react';
import { Alert, Badge, Button, Stamp } from '@ui';
import { clearedSubject } from './review';
import type { ReviewDraft, Subject } from './types';

export interface StampActionProps {
  subject: Subject;
  draft: ReviewDraft;
  dirty: boolean;
  voiceOnFile: boolean;
  canEnroll: boolean;
  saving: boolean;
  error: string | null;
  onStamp: () => void;
  onWithdraw: () => void;
}

type EvidenceState = 'ready' | 'pending' | 'missing';

const evidenceIcon = {
  ready: Check,
  pending: Clock3,
  missing: X,
} as const;

const evidenceBadge = {
  ready: { label: 'Ready', variant: 'success' },
  pending: { label: 'Pending enrollment', variant: 'warning' },
  missing: { label: 'Missing', variant: 'danger' },
} as const;

function EvidenceItem({
  label,
  state,
  detail,
}: {
  label: string;
  state: EvidenceState;
  detail: string;
}) {
  const Icon = evidenceIcon[state];
  const badge = evidenceBadge[state];
  return (
    <li className="flex items-start gap-2">
      <span
        aria-hidden="true"
        className={
          state === 'ready'
            ? 'mt-0.5 text-success-700'
            : state === 'pending'
              ? 'mt-0.5 text-warning-700'
              : 'mt-0.5 text-danger-700'
        }
      >
        <Icon size={16} />
      </span>
      <span className="min-w-0">
        <span className="flex flex-wrap items-center gap-2 text-sm font-medium text-fg">
          {label}
          <Badge variant={badge.variant}>{badge.label}</Badge>
        </span>
        <span className="block text-xs text-fg-muted">{detail}</span>
      </span>
    </li>
  );
}

/**
 * Stamp half of the subject sheet: the evidence checklist, the stamp/withdraw
 * controls and the inline failure message. It is presentational; the page owns
 * enrollment, the match write and the reload.
 */
export function StampAction({
  subject,
  draft,
  dirty,
  voiceOnFile,
  canEnroll,
  saving,
  error,
  onStamp,
  onWithdraw,
}: StampActionProps) {
  const cleared = clearedSubject(subject);
  // The Stamp animation is a reward for this attempt only: remember what was
  // filed when the user pressed, and animate only when that exact draft lands
  // as a fresh clearance (never on an already-cleared subject).
  const attempt = useRef<{
    personId: string;
    faceTrackId: string;
    wasCleared: boolean;
  } | null>(null);

  const personName =
    draft.personId && subject.personId === draft.personId
      ? (subject.personName ?? 'the selected person')
      : 'the selected person';
  const identity = draft.personId.trim().length > 0;
  const face = draft.faceTrackId.trim().length > 0;
  const voice = voiceOnFile || canEnroll;
  const canStamp = identity && face && voice && !saving;
  const showVerdict = cleared && !dirty;

  const animate =
    cleared &&
    !dirty &&
    attempt.current !== null &&
    !attempt.current.wasCleared &&
    attempt.current.personId === (subject.personId ?? '') &&
    attempt.current.faceTrackId === (subject.faceTrackId ?? '');

  const stamp = () => {
    attempt.current = {
      personId: draft.personId,
      faceTrackId: draft.faceTrackId,
      wasCleared: cleared,
    };
    onStamp();
  };

  return (
    <div className="space-y-4">
      <ul className="space-y-3">
        <EvidenceItem
          label="Identity"
          state={identity ? 'ready' : 'missing'}
          detail={
            identity
              ? `${personName} is assigned.`
              : 'Choose a person from the roster.'
          }
        />
        <EvidenceItem
          label="Face"
          state={face ? 'ready' : 'missing'}
          detail={
            face
              ? 'A face track is mounted.'
              : 'Choose a face from the face exhibit.'
          }
        />
        <EvidenceItem
          label="Voice"
          state={voiceOnFile ? 'ready' : canEnroll ? 'pending' : 'missing'}
          detail={
            voiceOnFile
              ? 'A show-scoped voiceprint is on file.'
              : canEnroll
                ? 'No sample on file; this episode will be enrolled before confirming.'
                : 'No mic source for this subject, so no voiceprint can be enrolled.'
          }
        />
      </ul>

      {showVerdict ? (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Stamp
            label="Cleared"
            tone="success"
            rotate="left"
            size="sm"
            animate={animate}
          />
          <Button
            variant="secondary"
            size="sm"
            onClick={onWithdraw}
            disabled={saving}
            loading={saving}
          >
            Withdraw
          </Button>
        </div>
      ) : (
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={stamp} disabled={!canStamp} loading={saving}>
            {dirty && subject.confirmed ? 'Re-confirm changes' : 'Stamp identity'}
          </Button>
          {subject.confirmed && !dirty ? (
            <Button
              variant="secondary"
              size="sm"
              onClick={onWithdraw}
              disabled={saving}
            >
              Withdraw
            </Button>
          ) : null}
        </div>
      )}

      {!canStamp && !saving && !showVerdict ? (
        <p className="text-xs text-fg-muted">
          Stamping needs a person, a face track and voice evidence.
        </p>
      ) : null}

      {error ? (
        <Alert variant="danger" role="alert">
          {error}
        </Alert>
      ) : null}
    </div>
  );
}
