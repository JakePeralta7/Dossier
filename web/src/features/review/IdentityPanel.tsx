import { useEffect, useState } from 'react';
import { Combine, UserPlus } from 'lucide-react';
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
import type { Person } from '../../api/types';
import { clearedSubject } from './review';
import type { ReviewDraft, Subject } from './types';

export interface IdentityPanelProps {
  subject: Subject;
  draft: ReviewDraft;
  dirty: boolean;
  people: Person[];
  showId: string;
  onPersonChange: (personId: string) => void;
  onPeopleChange: (people: Person[]) => void;
  onOpenMerge: () => void;
}

function metric(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : '0.000';
}

function identityState(
  subject: Subject,
  draft: ReviewDraft,
  dirty: boolean,
): { label: string; variant: BadgeVariant } {
  if (dirty) return { label: 'Unsaved changes', variant: 'warning' };
  if (clearedSubject(subject)) return { label: 'Cleared', variant: 'success' };
  if (subject.confirmed) return { label: 'Confirmed', variant: 'info' };
  if (draft.personId) return { label: 'Person selected', variant: 'warning' };
  return { label: 'Unassigned', variant: 'neutral' };
}

/**
 * Identity half of the subject sheet: the roster picker, an inline
 * create-person flow, the recorded suggestion's provenance and the merge
 * entry point. It only edits the review draft; the stamp action persists it.
 */
export function IdentityPanel({
  subject,
  draft,
  dirty,
  people,
  showId,
  onPersonChange,
  onPeopleChange,
  onOpenMerge,
}: IdentityPanelProps) {
  const [createOpen, setCreateOpen] = useState(false);
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [saving, setSaving] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const selectedPerson =
    people.find((person) => person.id === draft.personId) ?? null;
  const state = identityState(subject, draft, dirty);
  const method = subject.method || 'none';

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
      description: 'Clear the person from this subject',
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
            <Combine size={14} /> Same person as…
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
        <p className="case-meta">Suggestion</p>
        {subject.personId ? (
          <p className="mt-1 text-sm text-fg">
            <span className="font-medium">
              {subject.personName ?? 'Unknown person'}
            </span>
            <span className="text-fg-muted">
              {' '}
              · score {metric(subject.score)} · margin {metric(subject.margin)} ·
              method {method}
            </span>
          </p>
        ) : (
          <p className="mt-1 text-sm text-fg">
            No match
            <span className="text-fg-muted">
              {' '}
              · score {metric(subject.score)} · margin {metric(subject.margin)} ·
              method {method}
            </span>
          </p>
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
