import { useEffect, useState } from 'react';
import { Combine, Split, UserPlus, X } from 'lucide-react';
import {
  Badge,
  Button,
  Combobox,
  Dialog,
  Field,
  Input,
  type BadgeVariant,
  type ComboboxOption,
} from '@ui';
import { api } from '../../api/client';
import { operatorMessage } from '../../api/errors';
import type {
  FaceSuggestion,
  IdentityCandidate,
  IdentitySuggestions,
  Person,
} from '../../api/types';
import { clearedSubject, suggestionForCluster } from './review';
import type { ReviewDraft, Subject } from './types';

export interface IdentityPanelProps {
  subject: Subject;
  draft: ReviewDraft;
  dirty: boolean;
  people: Person[];
  showId: string;
  /** Advisory suggestions for the episode; `null` while unavailable. */
  suggestions: IdentitySuggestions | null;
  /** The suggestions read failed: advisory only, so the panel stays usable. */
  suggestionsUnavailable: boolean;
  /** The user dismissed this subject's suggestions for the page session. */
  suggestionsDismissed: boolean;
  onPersonChange: (personId: string) => void;
  onPeopleChange: (people: Person[]) => void;
  onFaceChange: (trackId: string) => void;
  onDismiss: () => void;
  onOpenMerge: () => void;
  onOpenSplit: () => void;
}

/** Voice rows shown before the rest are summarized. */
const VOICE_ROWS = 3;
/** Face tracks shown before the rest are cut off. */
const FACE_ROWS = 5;

function metric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : '0.000';
}

/** Episode time as `mm:ss` (minutes keep counting past an hour). */
function clock(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '--:--';
  const total = Math.floor(seconds);
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
}

/**
 * Short plain source for a backend threshold string: a calibrated model
 * sentence names the model and its metrics blob, so only the kind of
 * source is shown. Returns null for sources that say neither.
 */
function thresholdSourceLabel(source: string): string | null {
  const trimmed = source.trim();
  // Calibrated sources start with the model name (`model '…' version '…'`).
  // The settings fallback also mentions a model ("no calibrated … model
  // thresholds on record"), so it must be recognised by its settings lead.
  if (/^model\b/i.test(trimmed) || /metrics\["thresholds"\]/i.test(trimmed)) {
    return 'a calibrated model';
  }
  if (/setting/i.test(trimmed)) return 'settings';
  if (/model/i.test(trimmed)) return 'a calibrated model';
  return null;
}

/** The skip reason most relevant to one cluster: its own, else the first. */
function skipReason(skipped: string[], cluster: string): string | null {
  if (skipped.length === 0) return null;
  // The API quotes cluster names in cluster-specific reasons (`'SPEAKER_01'`),
  // so match the quoted name: a bare substring could hit a longer cluster name.
  const quoted = `'${cluster}'`;
  return skipped.find((reason) => reason.includes(quoted)) ?? skipped[0];
}

function VoiceCandidateRow({
  candidate,
  selected,
  subjectCode,
  onUse,
}: {
  candidate: IdentityCandidate;
  selected: boolean;
  subjectCode: string;
  onUse: (personId: string) => void;
}) {
  return (
    <li className="flex items-center justify-between gap-2">
      <div className="min-w-0">
        <p className="truncate text-sm text-fg">{candidate.person_name}</p>
        <p className="case-meta">score {metric(candidate.score)}</p>
      </div>
      <div className="flex shrink-0 flex-wrap items-center justify-end gap-1">
        {candidate.accepted ? <Badge variant="success">Threshold met</Badge> : null}
        {selected ? <Badge variant="info">Selected</Badge> : null}
        <Button
          size="xs"
          variant="secondary"
          disabled={selected}
          aria-label={`Use ${candidate.person_name} for ${subjectCode}`}
          onClick={() => onUse(candidate.person_id)}
        >
          Use
        </Button>
      </div>
    </li>
  );
}

function FaceSuggestionRow({
  suggestion,
  subjectCode,
  onUse,
}: {
  suggestion: FaceSuggestion;
  subjectCode: string;
  onUse: (trackId: string) => void;
}) {
  const top = suggestion.candidates[0];
  const range = `${clock(suggestion.start_s)}–${clock(suggestion.end_s)}`;
  return (
    <li className="flex items-center justify-between gap-2">
      <div className="min-w-0">
        <p className="text-sm text-fg">{range}</p>
        <p className="case-meta">
          quality {metric(suggestion.quality)}
          {top?.accepted ? ` · ${top.person_name} ${metric(top.score)}` : ''}
        </p>
      </div>
      <Button
        size="xs"
        variant="secondary"
        className="shrink-0"
        aria-label={`Use face ${range} for ${subjectCode}`}
        onClick={() => onUse(suggestion.face_track_id)}
      >
        Use face
      </Button>
    </li>
  );
}

/**
 * Advisory suggestions for one subject: ranked voice candidates and the face
 * tracks seen during its turns. Read-only: `Use` fills the draft, and the
 * stamp action remains the only writer.
 */
function SuggestionsBlock({
  subject,
  draft,
  suggestions,
  unavailable,
  onPersonChange,
  onFaceChange,
  onDismiss,
}: {
  subject: Subject;
  draft: ReviewDraft;
  suggestions: IdentitySuggestions | null;
  unavailable: boolean;
  onPersonChange: (personId: string) => void;
  onFaceChange: (trackId: string) => void;
  onDismiss: () => void;
}) {
  const clusterSuggestion = suggestionForCluster(suggestions, subject.cluster);
  const voice = clusterSuggestion?.voice_candidates ?? [];
  const faces = clusterSuggestion?.face_suggestions ?? [];
  const reason = suggestions
    ? skipReason(suggestions.skipped, subject.cluster)
    : null;
  const voiceSource = suggestions
    ? thresholdSourceLabel(suggestions.threshold_source)
    : null;
  const faceSource = suggestions
    ? thresholdSourceLabel(suggestions.face_threshold_source)
    : null;
  const empty = voice.length === 0 && faces.length === 0;

  return (
    <div
      role="group"
      aria-label="Suggestions"
      className="rounded-sm border border-border bg-bg-muted p-3"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="case-meta">Suggestions</p>
          {suggestions ? (
            <>
              <p className="mt-1 text-xs text-fg-muted">
                Voice thresholds{voiceSource ? ` from ${voiceSource}` : ''} · floor{' '}
                {metric(suggestions.match_floor)} · margin{' '}
                {metric(suggestions.match_margin)}
              </p>
              {faces.length > 0 ? (
                <p className="mt-1 text-xs text-fg-muted">
                  Face thresholds{faceSource ? ` from ${faceSource}` : ''} ·
                  floor {metric(suggestions.face_match_floor)} · margin{' '}
                  {metric(suggestions.face_match_margin)}
                </p>
              ) : null}
            </>
          ) : null}
          <p className="mt-1 text-xs text-fg-muted">
            Advisory: never satisfies clearance.
          </p>
        </div>
        <Button
          variant="ghost"
          size="xs"
          className="shrink-0"
          aria-label={`Dismiss suggestions for ${subject.code}`}
          onClick={onDismiss}
        >
          <X size={14} aria-hidden="true" /> Dismiss
        </Button>
      </div>

      {unavailable ? (
        <p className="mt-2 text-sm text-fg-muted">Suggestions unavailable</p>
      ) : empty ? (
        <p className="mt-2 text-sm text-fg-muted">
          No suggestions
          {reason ? <span> · {operatorMessage(reason)}</span> : null}
        </p>
      ) : (
        <>
          {voice.length > 0 ? (
            <div className="mt-3 space-y-2">
              <p className="case-meta">Voice candidates</p>
              <ul className="space-y-2">
                {voice.slice(0, VOICE_ROWS).map((candidate) => (
                  <VoiceCandidateRow
                    key={candidate.person_id}
                    candidate={candidate}
                    selected={draft.personId === candidate.person_id}
                    subjectCode={subject.code}
                    onUse={onPersonChange}
                  />
                ))}
              </ul>
              {voice.length > VOICE_ROWS ? (
                <p className="text-xs text-fg-muted">
                  {voice.length - VOICE_ROWS} more candidates
                </p>
              ) : null}
            </div>
          ) : null}

          {faces.length > 0 ? (
            <div className="mt-3 space-y-2">
              <p className="case-meta">Face tracks</p>
              <ul className="space-y-2">
                {faces.slice(0, FACE_ROWS).map((suggestion) => (
                  <FaceSuggestionRow
                    key={suggestion.face_track_id}
                    suggestion={suggestion}
                    subjectCode={subject.code}
                    onUse={onFaceChange}
                  />
                ))}
              </ul>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}

function identityState(
  subject: Subject,
  draft: ReviewDraft,
  dirty: boolean,
): { label: string; variant: BadgeVariant } {
  if (dirty) return { label: 'Unsaved changes', variant: 'warning' };
  if (clearedSubject(subject)) return { label: 'Cleared', variant: 'success' };
  if (draft.personId) {
    const confirmedMatch = subject.confirmed && draft.personId === (subject.personId ?? '');
    return {
      label: confirmedMatch ? 'Assigned' : 'Assigned (unconfirmed)',
      variant: 'warning',
    };
  }
  return { label: 'Unreviewed', variant: 'neutral' };
}

/**
 * Identity half of the subject sheet: the roster picker, an inline
 * create-person flow, the recorded suggestion's provenance and the merge
 * and split entry points. It only edits the review draft; the stamp action
 * persists it.
 */
export function IdentityPanel({
  subject,
  draft,
  dirty,
  people,
  showId,
  suggestions,
  suggestionsUnavailable,
  suggestionsDismissed,
  onPersonChange,
  onPeopleChange,
  onFaceChange,
  onDismiss,
  onOpenMerge,
  onOpenSplit,
}: IdentityPanelProps) {
  const [createOpen, setCreateOpen] = useState(false);
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [saving, setSaving] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const selectedPerson =
    people.find((person) => person.id === draft.personId) ?? null;
  const state = identityState(subject, draft, dirty);

  // A create dialog opened for one subject must never create a person for a
  // different subject the user has since selected.
  useEffect(() => {
    setCreateOpen(false);
    setCreateError(null);
  }, [subject.cluster]);

  const options: ComboboxOption[] = [
    {
      value: '',
      label: 'Unassigned',
      description: 'Clear the draft selection',
    },
    ...people.map((person) => ({
      value: person.id,
      label: person.name,
      description: person.role || undefined,
    })),
  ];

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) {
      setCreateError('Give the person a name.');
      return;
    }
    setSaving(true);
    setCreateError(null);
    try {
      const person = await api.createPerson({
        show_id: showId,
        name: trimmed,
        role: role.trim(),
        consent: { granted: true },
      });
      onPeopleChange(
        [...people.filter((item) => item.id !== person.id), person].sort((left, right) =>
          left.name.localeCompare(right.name),
        ),
      );
      onPersonChange(person.id);
      setName('');
      setRole('');
      setCreateOpen(false);
    } catch (err) {
      setCreateError(
        err instanceof Error ? err.message : 'Could not create the person.',
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-4">
      {suggestionsDismissed ? null : (
        <SuggestionsBlock
          subject={subject}
          draft={draft}
          suggestions={suggestions}
          unavailable={suggestionsUnavailable}
          onPersonChange={onPersonChange}
          onFaceChange={onFaceChange}
          onDismiss={onDismiss}
        />
      )}

      <div className="space-y-2">
        <Combobox
          label="Person"
          options={options}
          value={draft.personId}
          onChange={onPersonChange}
          placeholder="Unassigned"
          emptyMessage="No people in the roster"
        />
        <div className="flex flex-wrap gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setCreateOpen(true)}
          >
            <UserPlus size={14} /> Create person
          </Button>
          <Button variant="secondary" size="sm" onClick={onOpenMerge}>
            <Combine size={14} /> Merge with…
          </Button>
          <Button variant="secondary" size="sm" onClick={onOpenSplit}>
            <Split size={14} /> Split subject…
          </Button>
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-2">
        <div className="case-stat">
          <dt className="case-meta">Role</dt>
          <dd className="text-sm text-fg">{selectedPerson?.role || 'No role'}</dd>
        </div>
        <div className="case-stat">
          <dt className="case-meta">Identity state</dt>
          <dd>
            <Badge variant={state.variant}>{state.label}</Badge>
          </dd>
        </div>
      </dl>

      <div className="rounded-sm border border-border bg-bg-muted p-3">
        <p className="case-meta">Recorded match</p>
        {subject.personId ? (
          <p className="mt-1 text-sm text-fg">
            <span className="font-medium">
              {subject.personName ?? 'Unknown person'}
            </span>
          </p>
        ) : (
          <p className="mt-1 text-sm text-fg">No match</p>
        )}
        {draft.personId && draft.personId !== (subject.personId ?? '') ? (
          <p className="mt-1 text-xs text-fg-muted">
            Draft selection differs from the recorded match.
          </p>
        ) : null}
      </div>

      <Dialog
        open={createOpen}
        onOpenChange={(open) => {
          setCreateOpen(open);
          if (open) setCreateError(null);
        }}
        title="Create person"
        description="New people join the show roster and are selected for this subject."
        footer={
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setCreateOpen(false)}>
              Cancel
            </Button>
            <Button onClick={() => void create()} loading={saving}>
              Create person
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <Field label="Name">
            <Input
              value={name}
              onChange={(event) => setName(event.target.value)}
              autoFocus
            />
          </Field>
          <Field label="Role" hint="host, guest, producer…">
            <Input
              value={role}
              onChange={(event) => setRole(event.target.value)}
            />
          </Field>
          {createError ? (
            <p role="alert" className="text-sm text-danger-700">
              {createError}
            </p>
          ) : null}
        </div>
      </Dialog>
    </div>
  );
}
