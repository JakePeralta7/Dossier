import { useEffect, useState } from 'react';
import { KeyRound, ScanFace, UserPlus, Users } from 'lucide-react';
import { useParams } from 'react-router-dom';
import {
  Badge,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  ConfirmDialog,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
} from '@ui';
import { api } from '../api/client';
import type { Person, PersonDetail, ShowDetail } from '../api/types';

function hasConsent(person: Person): boolean {
  const consent = person.consent as Record<string, unknown>;
  return consent.granted === true || consent.status === 'granted';
}

export function PeoplePage() {
  const { id = '' } = useParams<{ id: string }>();
  const [show, setShow] = useState<ShowDetail | null>(null);
  const [people, setPeople] = useState<Person[]>([]);
  const [selected, setSelected] = useState<PersonDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [aliases, setAliases] = useState('');
  const [granted, setGranted] = useState(true);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [editing, setEditing] = useState<Person | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Person | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const load = async () => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const [showData, page] = await Promise.all([api.getShow(id), api.listPeople(id)]);
      setShow(showData);
      setPeople(page.items);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [id]);

  const openPerson = async (personId: string) => {
    try {
      setSelected(await api.getPerson(personId));
    } catch {
      setSelected(null);
    }
  };

  const openCreate = () => {
    setEditing(null);
    setName('');
    setRole('');
    setAliases('');
    setGranted(true);
    setFormError(null);
    setOpen(true);
  };

  const openEdit = (person: Person) => {
    setEditing(person);
    setName(person.name);
    setRole(person.role);
    setAliases(person.aliases.join(', '));
    setFormError(null);
    setOpen(true);
  };

  const closeDialog = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (!nextOpen) {
      setEditing(null);
      setFormError(null);
    }
  };

  const submit = async () => {
    const trimmed = name.trim();
    if (!trimmed) {
      setFormError('Give the person a name.');
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const parsedAliases = aliases
        .split(',')
        .map((item) => item.trim())
        .filter(Boolean);
      if (editing) {
        // Consent is not sent from the edit dialog: the roster row's
        // Grant/Revoke action stays the only consent path for existing people.
        const person = await api.updatePerson(editing.id, {
          name: trimmed,
          role: role.trim(),
          aliases: parsedAliases,
        });
        setPeople((current) =>
          current
            .map((item) => (item.id === person.id ? person : item))
            .sort((a, b) => a.name.localeCompare(b.name)),
        );
        if (selected?.id === person.id) {
          setSelected({ ...selected, ...person });
        }
      } else {
        const person = await api.createPerson({
          show_id: id,
          name: trimmed,
          role: role.trim(),
          aliases: parsedAliases,
          consent: granted ? { granted: true } : {},
        });
        setPeople((current) => [...current, person].sort((a, b) => a.name.localeCompare(b.name)));
      }
      setName('');
      setRole('');
      setAliases('');
      setGranted(true);
      setEditing(null);
      setOpen(false);
    } catch (err) {
      setFormError(
        err instanceof Error
          ? err.message
          : editing
            ? 'Could not save the person.'
            : 'Could not create the person.',
      );
    } finally {
      setSaving(false);
    }
  };

  const openDelete = (person: Person) => {
    setDeleteTarget(person);
    setDeleteError(null);
  };

  const closeDelete = (nextOpen: boolean) => {
    if (!nextOpen && !deleting) {
      setDeleteTarget(null);
      setDeleteError(null);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    const target = deleteTarget;
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deletePerson(target.id);
      setPeople((current) => current.filter((person) => person.id !== target.id));
      setDeleteTarget(null);
      if (selected?.id === target.id) {
        setSelected(null);
      }
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : 'Could not delete the person.');
    } finally {
      setDeleting(false);
    }
  };

  const toggleConsent = async (person: Person) => {
    const next = await api.updatePerson(person.id, {
      consent: hasConsent(person) ? {} : { granted: true },
    });
    setPeople((current) => current.map((item) => (item.id === next.id ? next : item)));
    if (selected?.id === next.id) {
      setSelected({ ...selected, ...next });
    }
  };

  return (
    <PageLayout
      title="People"
      subtitle={`Roster, voiceprints, faceprints, seats and consent — ${show?.name ?? 'show'}`}
      icon={<Users className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: show?.name ?? 'Show', to: `/shows/${id}` },
            { label: 'People' },
          ]}
        />
      }
      actions={
        <Button onClick={openCreate} disabled={!id}>
          <UserPlus size={16} /> Add person
        </Button>
      }
    >
      {loading ? (
        <Loading label="Loading roster…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : people.length === 0 ? (
        <EmptyState
          title="No people yet"
          description="Add the hosts and guests, then map diarization clusters to them on an episode."
          icon={<Users size={28} />}
          action={
            <Button onClick={openCreate}>
              <UserPlus size={16} /> Add the first person
            </Button>
          }
        />
      ) : (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <Card variant="bordered" padding="none">
            <CardHeader
              title="Roster"
              description="Consent is recorded per person; the Pensieve export skips a person without it."
            />
            <CardBody>
              <ul className="divide-y divide-border">
                {people.map((person) => (
                  <li key={person.id} className="py-3 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => void openPerson(person.id)}
                        className="min-w-0 text-left hover:text-accent-500"
                      >
                        <span className="block truncate font-medium text-fg">{person.name}</span>
                        <span className="block truncate text-xs text-fg-muted">
                          {person.role || 'No role'}
                          {person.aliases.length > 0 ? ` · ${person.aliases.join(', ')}` : ''}
                        </span>
                      </button>
                      <div className="flex items-center gap-2">
                        <Badge variant={hasConsent(person) ? 'success' : 'danger'}>
                          {hasConsent(person) ? 'consent granted' : 'no consent'}
                        </Badge>
                        <Button variant="ghost" size="sm" onClick={() => void toggleConsent(person)}>
                          {hasConsent(person) ? 'Revoke' : 'Grant'}
                        </Button>
                        <Button variant="ghost" size="sm" onClick={() => openEdit(person)}>
                          Edit
                        </Button>
                        <Button
                          variant="danger-outline"
                          size="sm"
                          onClick={() => openDelete(person)}
                        >
                          Delete
                        </Button>
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            </CardBody>
          </Card>

          <Card variant="bordered" padding="none">
            <CardHeader
              title={selected ? selected.name : 'Person detail'}
              description={
                selected
                  ? 'Voiceprints, faceprints, seats and microphones already enrolled.'
                  : 'Select a person to inspect their biometric samples.'
              }
            />
            <CardBody>
              {!selected ? (
                <EmptyState
                  title="Nothing selected"
                  description="Choose someone from the roster."
                  icon={<Users size={26} />}
                />
              ) : (
                <dl className="space-y-3 text-sm">
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Voiceprints</dt>
                    <dd className="text-fg">{selected.voiceprints.length}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Faceprints</dt>
                    <dd className="text-fg">{selected.faceprints.length}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Seats</dt>
                    <dd className="text-fg">{selected.seats.length}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Microphones</dt>
                    <dd className="text-fg">{selected.mics.length}</dd>
                  </div>
                  {selected.voiceprints.length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <p className="mb-2 text-xs uppercase tracking-wide text-fg-faint">
                        Latest voiceprints
                      </p>
                      <ul className="space-y-1">
                        {selected.voiceprints.slice(0, 6).map((print) => (
                          <li key={print.id} className="flex items-center justify-between gap-3 text-xs">
                            <span className="text-fg-muted">{print.model}</span>
                            <span className="text-fg">
                              <KeyRound className="inline" size={12} /> {print.quality.toFixed(2)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  {selected.faceprints.length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <p className="mb-2 text-xs uppercase tracking-wide text-fg-faint">
                        Latest faceprints
                      </p>
                      <ul className="space-y-1">
                        {selected.faceprints.slice(0, 6).map((print) => (
                          <li key={print.id} className="flex items-center justify-between gap-3 text-xs">
                            <span className="text-fg-muted">
                              {print.model}
                              {print.created_at
                                ? ` · ${new Date(print.created_at).toLocaleDateString()}`
                                : ''}
                            </span>
                            <span className="text-fg">
                              <ScanFace className="inline" size={12} /> {print.quality.toFixed(2)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  {selected.seats.length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <p className="mb-2 text-xs uppercase tracking-wide text-fg-faint">
                        Seats
                      </p>
                      <ul className="space-y-1">
                        {selected.seats.slice(0, 6).map((seat) => (
                          <li
                            key={seat.camera_key}
                            className="flex items-center justify-between gap-3 text-xs"
                          >
                            <span className="text-fg-muted">{seat.camera_key}</span>
                            <span className="text-fg">{seat.confidence.toFixed(2)}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  {selected.mics.length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <p className="mb-2 text-xs uppercase tracking-wide text-fg-faint">
                        Microphones
                      </p>
                      <ul className="space-y-1">
                        {selected.mics.slice(0, 6).map((mic) => (
                          <li
                            key={mic.track_title}
                            className="flex items-center justify-between gap-3 text-xs"
                          >
                            <span className="text-fg-muted">{mic.track_title}</span>
                            <span className="text-fg">
                              {mic.gain_db != null ? `${mic.gain_db} dB` : ''}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </dl>
              )}
            </CardBody>
          </Card>
        </div>
      )}

      <Dialog
        open={open}
        onOpenChange={closeDialog}
        title={editing ? 'Edit person' : 'Add person'}
        description={
          editing
            ? 'Update the roster entry. Consent stays on the Grant/Revoke action in the roster.'
            : "The roster is the show's ground truth; a cluster is only exported once a human confirms it."
        }
        footer={
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => closeDialog(false)}>
              Cancel
            </Button>
            <Button onClick={() => void submit()} loading={saving}>
              {editing ? 'Save changes' : 'Add person'}
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <Field label="Name">
            <Input value={name} onChange={(event) => setName(event.target.value)} autoFocus />
          </Field>
          <Field label="Role">
            <Input
              value={role}
              onChange={(event) => setRole(event.target.value)}
              placeholder="host, guest, producer…"
            />
          </Field>
          <Field label="Aliases" hint="Comma-separated">
            <Input value={aliases} onChange={(event) => setAliases(event.target.value)} />
          </Field>
          {editing ? null : (
            <CheckboxField
              id="consent-granted"
              label="Consent granted for model export"
              checked={granted}
              onChange={setGranted}
            />
          )}
          {formError ? <p className="text-sm text-danger">{formError}</p> : null}
        </div>
      </Dialog>

      <ConfirmDialog
        open={deleteTarget !== null}
        onOpenChange={closeDelete}
        title={deleteTarget ? `Delete ${deleteTarget.name}?` : 'Delete person?'}
        description={
          deleteTarget
            ? `This removes ${deleteTarget.name} from the roster permanently, along with their voiceprints and faceprints (enrollments), seats and microphones. Episode matches that name them are deleted too.`
            : undefined
        }
        error={
          deleteError ? <p className="text-sm text-danger">{deleteError}</p> : undefined
        }
        confirmLabel="Delete"
        loading={deleting}
        onConfirm={() => void confirmDelete()}
      />
    </PageLayout>
  );
}
