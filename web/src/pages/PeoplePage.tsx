import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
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
  Meter,
  PageLayout,
  Spinner,
} from "@ui";
import { KeyRound, ScanFace, ShieldCheck, ShieldX, UserPlus, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api } from "../api/client";
import { QUERY_KEYS } from "../api/query-keys";
import type { Page, Person, PersonDetail, Seat } from "../api/types";

function hasConsent(person: Person): boolean {
  const consent = person.consent as Record<string, unknown>;
  return consent.granted === true || consent.status === "granted";
}

/** Initials avatar text (decorative; the name beside it is the label). */
function personInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "?";
  return parts
    .slice(0, 2)
    .map((part) => part.charAt(0))
    .join("")
    .toUpperCase();
}

function PersonAvatar({ name }: { name: string }) {
  return (
    <span
      aria-hidden="true"
      className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-accent-500 text-sm font-semibold text-accent-fg"
    >
      {personInitials(name)}
    </span>
  );
}

/** Seat confidence as visible text (never the bar alone), clamped to 0-100%. */
function seatConfidenceLabel(confidence: number): string {
  const clamped = Number.isFinite(confidence) ? Math.min(1, Math.max(0, confidence)) : 0;
  const pct = Math.round(clamped * 100);
  const band = clamped >= 0.9 ? "High" : clamped >= 0.7 ? "Medium" : "Low";
  return `${pct}% · ${band} confidence`;
}

function seatConfidencePct(confidence: number): number {
  if (!Number.isFinite(confidence)) return 0;
  return Math.round(Math.min(1, Math.max(0, confidence)) * 100);
}

function SeatEditor({
  seat,
  onSave,
}: {
  seat: Seat;
  onSave: (cx: number, cy: number) => Promise<void>;
}) {
  const [cx, setCx] = useState(String(seat.cx));
  const [cy, setCy] = useState(String(seat.cy));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setCx(String(seat.cx));
    setCy(String(seat.cy));
  }, [seat.cx, seat.cy]);
  const save = async () => {
    const nextCx = Number(cx);
    const nextCy = Number(cy);
    if (
      !Number.isFinite(nextCx) ||
      !Number.isFinite(nextCy) ||
      nextCx < 0 ||
      nextCx > 1 ||
      nextCy < 0 ||
      nextCy > 1
    ) {
      setError("Centre must be a number between 0 and 1.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await onSave(nextCx, nextCy);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save the seat.");
    } finally {
      setSaving(false);
    }
  };
  const inputClass =
    "w-16 rounded-sm border border-border bg-bg-surface px-1 py-0.5 text-xs text-fg";
  return (
    <span className="flex flex-wrap items-center gap-1">
      <span aria-hidden="true" className="text-fg-muted">
        x
      </span>
      <input
        aria-label={"Seat centre x for " + seat.camera_key}
        className={inputClass}
        inputMode="decimal"
        value={cx}
        onChange={(event) => setCx(event.target.value)}
      />
      <span aria-hidden="true" className="text-fg-muted">
        y
      </span>
      <input
        aria-label={"Seat centre y for " + seat.camera_key}
        className={inputClass}
        inputMode="decimal"
        value={cy}
        onChange={(event) => setCy(event.target.value)}
      />
      <Button variant="ghost" size="xs" disabled={saving} onClick={() => void save()}>
        Save seat
      </Button>
      {error ? (
        <span role="alert" className="text-danger-700">
          {error}
        </span>
      ) : null}
    </span>
  );
}
export function PeoplePage() {
  const { id = "" } = useParams<{ id: string }>();
  const queryClient = useQueryClient();
  const showQuery = useQuery({
    queryKey: QUERY_KEYS.shows.detail(id),
    queryFn: ({ signal }) => api.getShow(id, signal),
    enabled: Boolean(id),
  });
  const peopleQuery = useQuery({
    queryKey: QUERY_KEYS.people.list(id),
    queryFn: ({ signal }) => api.listPeople(id, "", 500, signal),
    enabled: Boolean(id),
  });
  const show = showQuery.data ?? null;
  const people = peopleQuery.data?.items ?? [];
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selectedQuery = useQuery({
    queryKey: QUERY_KEYS.people.detail(selectedId ?? ""),
    queryFn: ({ signal }) => api.getPerson(selectedId as string, signal),
    enabled: Boolean(selectedId),
    retry: false,
  });
  const selected: PersonDetail | null =
    selectedId && selectedQuery.data?.id === selectedId ? selectedQuery.data : null;
  const loading = showQuery.isPending || peopleQuery.isPending;
  const error = showQuery.error ?? peopleQuery.error;
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [role, setRole] = useState("");
  const [aliases, setAliases] = useState("");
  const [granted, setGranted] = useState(true);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [editing, setEditing] = useState<Person | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Person | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const load = async () => {
    await Promise.all([showQuery.refetch(), peopleQuery.refetch()]);
  };
  const updatePersonMut = useMutation({
    mutationFn: (vars: {
      personId: string;
      input: {
        name?: string;
        role?: string;
        aliases?: string[];
        consent?: Record<string, unknown>;
      };
    }) => api.updatePerson(vars.personId, vars.input),
  });
  const createPersonMut = useMutation({
    mutationFn: (input: {
      show_id: string;
      name: string;
      role?: string;
      aliases?: string[];
      consent?: Record<string, unknown>;
    }) => api.createPerson(input),
  });
  const deletePersonMut = useMutation({
    mutationFn: (personId: string) => api.deletePerson(personId),
  });
  const setSeatMut = useMutation({
    mutationFn: (vars: {
      personId: string;
      cameraKey: string;
      input: { cx: number; cy: number; confidence: number };
    }) => api.setPersonSeat(vars.personId, vars.cameraKey, vars.input),
  });

  const openPerson = (personId: string) => {
    setSelectedId(personId);
  };

  const openCreate = () => {
    setEditing(null);
    setName("");
    setRole("");
    setAliases("");
    setGranted(true);
    setFormError(null);
    setOpen(true);
  };

  const openEdit = (person: Person) => {
    setEditing(person);
    setName(person.name);
    setRole(person.role);
    setAliases(person.aliases.join(", "));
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
      setFormError("Give the person a name.");
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const parsedAliases = aliases
        .split(",")
        .map((item) => item.trim())
        .filter(Boolean);
      if (editing) {
        // Consent is not sent from the edit dialog: the roster row's
        // Grant/Revoke action stays the only consent path for existing people.
        const person = await updatePersonMut.mutateAsync({
          personId: editing.id,
          input: { name: trimmed, role: role.trim(), aliases: parsedAliases },
        });
        queryClient.setQueryData<Page<Person>>(QUERY_KEYS.people.list(id), (current) =>
          current
            ? {
                ...current,
                items: current.items
                  .map((item) => (item.id === person.id ? person : item))
                  .sort((a, b) => a.name.localeCompare(b.name)),
              }
            : current,
        );
        if (selected?.id === person.id) {
          queryClient.setQueryData<PersonDetail>(QUERY_KEYS.people.detail(person.id), (current) =>
            current ? { ...current, ...person } : current,
          );
        }
      } else {
        const person = await createPersonMut.mutateAsync({
          show_id: id,
          name: trimmed,
          role: role.trim(),
          aliases: parsedAliases,
          consent: granted ? { granted: true } : {},
        });
        queryClient.setQueryData<Page<Person>>(QUERY_KEYS.people.list(id), (current) =>
          current
            ? {
                ...current,
                items: [...current.items, person].sort((a, b) => a.name.localeCompare(b.name)),
                total: current.total + 1,
              }
            : current,
        );
      }
      setName("");
      setRole("");
      setAliases("");
      setGranted(true);
      setEditing(null);
      setOpen(false);
    } catch (err) {
      setFormError(
        err instanceof Error
          ? err.message
          : editing
            ? "Could not save the person."
            : "Could not create the person.",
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
      await deletePersonMut.mutateAsync(target.id);
      queryClient.setQueryData<Page<Person>>(QUERY_KEYS.people.list(id), (current) =>
        current
          ? {
              ...current,
              items: current.items.filter((person) => person.id !== target.id),
              total: Math.max(0, current.total - 1),
            }
          : current,
      );
      setDeleteTarget(null);
      if (selected?.id === target.id) {
        setSelectedId(null);
      }
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Could not delete the person.");
    } finally {
      setDeleting(false);
    }
  };

  const toggleConsent = async (person: Person) => {
    const next = await updatePersonMut.mutateAsync({
      personId: person.id,
      input: { consent: hasConsent(person) ? {} : { granted: true } },
    });
    queryClient.setQueryData<Page<Person>>(QUERY_KEYS.people.list(id), (current) =>
      current
        ? { ...current, items: current.items.map((item) => (item.id === next.id ? next : item)) }
        : current,
    );
    if (selected?.id === next.id) {
      queryClient.setQueryData<PersonDetail>(QUERY_KEYS.people.detail(next.id), (current) =>
        current ? { ...current, ...next } : current,
      );
    }
  };

  const saveSeat = async (cameraKey: string, cx: number, cy: number, confidence: number) => {
    if (!selected) return;
    await setSeatMut.mutateAsync({
      personId: selected.id,
      cameraKey,
      input: { cx, cy, confidence },
    });
    await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.people.detail(selected.id) });
  };

  return (
    <PageLayout
      title="People"
      subtitle={`Roster, voiceprints, faceprints, seats and consent — ${show?.name ?? "show"}`}
      icon={<Users className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: "Shows", to: "/shows" },
            { label: show?.name ?? "Show", to: `/shows/${id}` },
            { label: "People" },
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
          description="Add the hosts and guests, then name each speaker on an episode."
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
                      <span className="flex min-w-0 flex-1 items-center gap-3">
                        <PersonAvatar name={person.name} />
                        <button
                          type="button"
                          onClick={() => openPerson(person.id)}
                          aria-current={selectedId === person.id ? "true" : undefined}
                          className="focus-ring min-w-0 rounded-sm text-left hover:text-accent-500"
                        >
                          <span className="block break-words font-medium text-fg">
                            {person.name}
                          </span>
                          <span className="block text-xs text-fg-muted">
                            {person.role || "No role"}
                          </span>
                          {person.aliases.length > 0 ? (
                            <span className="block break-words text-xs text-fg-muted">
                              Also known as {person.aliases.join(", ")}
                            </span>
                          ) : null}
                        </button>
                      </span>
                      <div className="flex min-w-0 flex-wrap items-center justify-end gap-2">
                        <span className="inline-flex items-center gap-1">
                          {hasConsent(person) ? (
                            <ShieldCheck
                              size={14}
                              aria-hidden="true"
                              className="text-success-700"
                            />
                          ) : (
                            <ShieldX size={14} aria-hidden="true" className="text-danger-700" />
                          )}
                          <Badge variant={hasConsent(person) ? "success" : "danger"}>
                            {hasConsent(person) ? "consent granted" : "no consent"}
                          </Badge>
                        </span>
                        <Button
                          variant="ghost"
                          size="sm"
                          startIcon={
                            hasConsent(person) ? (
                              <ShieldX size={14} aria-hidden="true" />
                            ) : (
                              <ShieldCheck size={14} aria-hidden="true" />
                            )
                          }
                          onClick={() => void toggleConsent(person)}
                        >
                          {hasConsent(person) ? "Revoke" : "Grant"}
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
            <CardHeader title={selected ? selected.name : "Person detail"} />
            <CardBody>
              {selectedId && selectedQuery.isPending ? (
                <p
                  role="status"
                  aria-busy="true"
                  className="flex items-center gap-2 text-sm text-fg-muted"
                >
                  <Spinner /> Loading person details…
                </p>
              ) : selectedId && selectedQuery.isError ? (
                <div className="space-y-3">
                  <p role="alert" className="text-sm text-danger-700">
                    Could not load this person. Check the show is reachable, then try again.
                  </p>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void selectedQuery.refetch()}
                  >
                    Retry
                  </Button>
                </div>
              ) : !selected ? (
                <EmptyState
                  title="Nothing selected"
                  description="Choose someone from the roster to see their voiceprints, faceprints, seats and microphones."
                  icon={<Users size={26} />}
                />
              ) : (
                <dl className="space-y-3 text-sm">
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Role</dt>
                    <dd className="text-right text-fg">{selected.role || "No role"}</dd>
                  </div>
                  {selected.aliases.length > 0 ? (
                    <div className="flex justify-between gap-3">
                      <dt className="text-fg-muted">Aliases</dt>
                      <dd className="min-w-0 break-words text-right text-fg">
                        {selected.aliases.join(", ")}
                      </dd>
                    </div>
                  ) : null}
                  <div className="flex justify-between gap-3">
                    <dt className="text-fg-muted">Consent</dt>
                    <dd className="text-fg">
                      {hasConsent(selected) ? "Consent granted" : "No consent"}
                    </dd>
                  </div>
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
                    <dd className="text-fg">{(selected.mics ?? []).length}</dd>
                  </div>
                  {selected.voiceprints.length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <p className="mb-2 text-xs uppercase tracking-wide text-fg-faint">
                        Latest voiceprints
                      </p>
                      <ul className="space-y-1">
                        {selected.voiceprints.slice(0, 6).map((print) => (
                          <li
                            key={print.id}
                            className="flex items-center justify-between gap-3 text-xs"
                          >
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
                          <li
                            key={print.id}
                            className="flex items-center justify-between gap-3 text-xs"
                          >
                            <span className="text-fg-muted">
                              {print.model}
                              {print.created_at
                                ? ` · ${new Date(print.created_at).toLocaleDateString()}`
                                : ""}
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
                      <ul className="space-y-1">
                        {selected.seats.slice(0, 6).map((seat) => (
                          <li key={seat.camera_key} className="space-y-1 text-xs">
                            <span className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                              <span className="min-w-0 break-all text-fg-muted">
                                {seat.camera_key}
                              </span>
                              <span className="text-fg">
                                {seatConfidenceLabel(seat.confidence)}
                              </span>
                            </span>
                            <Meter
                              value={seatConfidencePct(seat.confidence)}
                              max={100}
                              ariaLabel={`Seat confidence for ${seat.camera_key}: ${seatConfidenceLabel(seat.confidence)}`}
                            />
                            <SeatEditor
                              seat={seat}
                              onSave={(cx, cy) =>
                                saveSeat(seat.camera_key, cx, cy, seat.confidence)
                              }
                            />
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  {(selected.mics ?? []).length > 0 ? (
                    <div className="border-t border-border pt-3">
                      <ul className="space-y-1">
                        {(selected.mics ?? []).slice(0, 6).map((mic) => (
                          <li
                            key={mic.track_title}
                            className="flex items-center justify-between gap-3 text-xs"
                          >
                            <span className="text-fg-muted">{mic.track_title}</span>
                            <span className="text-fg">
                              {mic.gain_db != null ? `${mic.gain_db} dB` : ""}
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
        title={editing ? "Edit person" : "Add person"}
        description={
          editing ? "Consent stays on the Grant/Revoke action in the roster." : undefined
        }
        footer={
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => closeDialog(false)}>
              Cancel
            </Button>
            <Button onClick={() => void submit()} loading={saving}>
              {editing ? "Save changes" : "Add person"}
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
        title={deleteTarget ? `Delete ${deleteTarget.name}?` : "Delete person?"}
        description={
          deleteTarget
            ? `This removes ${deleteTarget.name} from the roster permanently, along with their voiceprints and faceprints, seats and microphones. Episode matches that name them are deleted too.`
            : undefined
        }
        error={deleteError ? <p className="text-sm text-danger">{deleteError}</p> : undefined}
        confirmLabel={deleteTarget ? `Delete ${deleteTarget.name}` : "Delete person"}
        loading={deleting}
        onConfirm={() => void confirmDelete()}
      />
    </PageLayout>
  );
}
