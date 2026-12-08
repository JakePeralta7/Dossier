import { useEffect, useState } from 'react';
import { Download, ImageOff, Mic, Scissors, UserPlus } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import {
  Badge,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  Combobox,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
  Select,
  Switch,
  cn,
} from '@ui';
import { api } from '../api/client';
import { formatDuration, speakerLabel } from '../api/format';
import type {
  EpisodeDetail,
  FaceTrack,
  MatchOverview,
  Person,
} from '../api/types';
import { useEpisodeJobs } from '../features/timeline/useEpisodeJobs';

interface Draft {
  personId: string;
  faceTrackId: string;
  confirmed: boolean;
}

export function MappingPage() {
  const { id = '' } = useParams<{ id: string }>();
  const [episode, setEpisode] = useState<EpisodeDetail | null>(null);
  const [rows, setRows] = useState<MatchOverview[]>([]);
  const [people, setPeople] = useState<Person[]>([]);
  const [tracks, setTracks] = useState<FaceTrack[]>([]);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [saving, setSaving] = useState<string | null>(null);
  const [enrolling, setEnrolling] = useState<string | null>(null);
  const [rowErrors, setRowErrors] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [failedThumbs, setFailedThumbs] = useState<Record<string, boolean>>({});
  const [newPersonFor, setNewPersonFor] = useState<string | null>(null);
  const [newName, setNewName] = useState('');
  const [newRole, setNewRole] = useState('');
  const [creating, setCreating] = useState(false);
  const [newError, setNewError] = useState<string | null>(null);
  const [mergeFrom, setMergeFrom] = useState<string | null>(null);
  const [mergeInto, setMergeInto] = useState('');
  const [merging, setMerging] = useState(false);
  const [mergeError, setMergeError] = useState<string | null>(null);
  const { jobs, refresh: refreshJobs } = useEpisodeJobs(id);

  const load = async () => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const detail = await api.getEpisode(id);
      setEpisode(detail);
      const [matches, peoplePage, trackPage] = await Promise.all([
        api.listMatches(id),
        api.listPeople(detail.show_id),
        api.listTracks(id),
      ]);
      setRows(matches);
      setPeople(peoplePage.items);
      setTracks(trackPage.items);
      setDrafts(
        Object.fromEntries(
          matches.map((row) => [
            row.cluster,
            {
              personId: row.person_id ?? '',
              faceTrackId: row.face_track_id ?? '',
              confirmed: row.confirmed,
            },
          ]),
        ),
      );
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [id]);

  const completedJobs = jobs
    .filter((job) => job.status === 'succeeded')
    .map((job) => job.id)
    .join(',');
  useEffect(() => {
    if (completedJobs) void load();
    // Reload the clusters when an analysis job finishes while this page is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [completedJobs]);

  const updateDraft = (cluster: string, patch: Partial<Draft>) => {
    setDrafts((current) => {
      const existing = current[cluster] ?? {
        personId: '',
        faceTrackId: '',
        confirmed: false,
      };
      return { ...current, [cluster]: { ...existing, ...patch } };
    });
  };

  const save = async (cluster: string) => {
    const draft = drafts[cluster];
    if (!draft) return;
    if (draft.confirmed && !draft.personId) {
      setRowErrors((current) => ({
        ...current,
        [cluster]: 'Choose a person before confirming this cluster.',
      }));
      return;
    }
    setSaving(cluster);
    setRowErrors((current) => ({ ...current, [cluster]: '' }));
    setNotice(null);
    try {
      await api.upsertMatch(id, {
        cluster,
        person_id: draft.personId || null,
        face_track_id: draft.faceTrackId || null,
        confirmed: draft.confirmed,
      });
      await load();
      setNotice(`${cluster} saved.`);
    } catch (err) {
      setRowErrors((current) => ({
        ...current,
        [cluster]: err instanceof Error ? err.message : 'Could not save the match.',
      }));
    } finally {
      setSaving(null);
    }
  };

  const enroll = async (cluster: string) => {
    const draft = drafts[cluster];
    if (!draft?.personId) return;
    setEnrolling(cluster);
    setRowErrors((current) => ({ ...current, [cluster]: '' }));
    setNotice(null);
    try {
      await api.enrollVoice(draft.personId, id, cluster);
      setNotice(`Voiceprint enrolled for ${cluster}.`);
    } catch (err) {
      setRowErrors((current) => ({
        ...current,
        [cluster]:
          err instanceof Error ? err.message : 'Could not enroll the voiceprint.',
      }));
    } finally {
      setEnrolling(null);
    }
  };

  const openNewPerson = (cluster: string) => {
    const suggested = speakerLabel(cluster);
    const existing = people.find(
      (person) => person.name.toLocaleLowerCase() === suggested.toLocaleLowerCase(),
    );
    if (existing) {
      updateDraft(cluster, { personId: existing.id });
      setNotice(`${existing.name} selected. Save the row to confirm the mapping.`);
      return;
    }
    setNewPersonFor(cluster);
    setNewName(suggested);
    setNewRole('');
    setNewError(null);
  };

  const createPerson = async () => {
    if (!episode || !newPersonFor) return;
    const name = newName.trim();
    if (!name) {
      setNewError('Give the person a name.');
      return;
    }
    setCreating(true);
    setNewError(null);
    try {
      const person = await api.createPerson({
        show_id: episode.show_id,
        name,
        role: newRole.trim(),
        consent: { granted: true },
      });
      setPeople((current) =>
        [...current, person].sort((left, right) => left.name.localeCompare(right.name)),
      );
      updateDraft(newPersonFor, { personId: person.id });
      setNewPersonFor(null);
      setNotice(`${person.name} added. Save the row to confirm the mapping.`);
    } catch (err) {
      setNewError(
        err instanceof Error ? err.message : 'Could not create the person.',
      );
    } finally {
      setCreating(false);
    }
  };

  const openMerge = (cluster: string) => {
    const other = rows.find((row) => row.cluster !== cluster);
    setMergeFrom(cluster);
    setMergeInto(other?.cluster ?? '');
    setMergeError(null);
  };

  const merge = async () => {
    if (!mergeFrom || !mergeInto) return;
    setMerging(true);
    setMergeError(null);
    try {
      const result = await api.mergeClusters(id, mergeFrom, mergeInto);
      setMergeFrom(null);
      await load();
      setNotice(
        `Moved ${result.moved_turns} turn(s) from ${speakerLabel(result.from_cluster)} into ${speakerLabel(result.into_cluster)}.`,
      );
    } catch (err) {
      setMergeError(err instanceof Error ? err.message : 'Could not merge the clusters.');
    } finally {
      setMerging(false);
    }
  };

  const runExport = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await api.exportEpisode(id);
      await refreshJobs();
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Could not start the export.');
    } finally {
      setExporting(false);
    }
  };

  const exportJob = jobs.find((job) => job.kind === 'export_labels');
  const confirmedCount = rows.filter((row) => row.confirmed).length;
  const personOptions = [
    { value: '', label: 'Unassigned' },
    ...people.map((person) => ({
      value: person.id,
      label: person.name,
      description: person.role || undefined,
    })),
  ];

  return (
    <PageLayout
      title="Mapping"
      subtitle={
        episode ? (
          <span>
            {episode.title || 'Episode'} · {confirmedCount} of {rows.length} confirmed
          </span>
        ) : (
          id || 'Unknown episode'
        )
      }
      maxWidth="xl"
      icon={<Scissors className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: 'Show', to: episode ? `/shows/${episode.show_id}` : '/shows' },
            { label: episode?.title || id || 'Episode', to: `/episodes/${id}` },
            { label: 'Mapping' },
          ]}
        />
      }
      actions={
        <>
          <Link className="text-sm text-accent-600 hover:underline" to={`/episodes/${id}`}>
            Timeline
          </Link>
          <Button
            variant="secondary"
            loading={exporting}
            disabled={rows.length === 0}
            onClick={() => void runExport()}
          >
            <Download size={16} /> Export labels
          </Button>
        </>
      }
    >
      {loading ? (
        <Loading label="Loading clusters…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : rows.length === 0 ? (
        <Card variant="bordered" padding="none">
          <CardBody>
            <EmptyState
              title="No clusters yet"
              description="Analysis creates one row per detected speaker. Name them, assign faces, then confirm; only confirmed rows are exported."
              icon={<Mic size={28} />}
            />
          </CardBody>
        </Card>
      ) : (
        <div className="space-y-4">
          {exportError ? (
            <p role="alert" className="text-sm text-danger-700">
              {exportError}
            </p>
          ) : null}
          {notice ? (
            <p role="status" className="text-sm text-success-700">
              {notice}
            </p>
          ) : null}
          {exportJob ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span className="font-medium text-fg">Label export</span>
                  <span className={exportJob.status === 'failed' ? 'text-danger-700' : 'text-fg-muted'}>
                    {exportJob.status} · {Math.round(exportJob.progress * 100)}%
                  </span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                  <div
                    className={cn(
                      'h-full rounded-full transition-[width]',
                      exportJob.status === 'failed' ? 'bg-danger-500' : 'bg-accent-500',
                    )}
                    style={{
                      width: `${Math.max(0, Math.min(100, exportJob.progress * 100))}%`,
                    }}
                  />
                </div>
                {exportJob.message ? (
                  <p className="mt-1 truncate text-xs text-fg-subtle">{exportJob.message}</p>
                ) : null}
              </CardBody>
            </Card>
          ) : null}

          <div className="grid gap-4 lg:grid-cols-2">
            {rows.map((row) => {
              const draft = drafts[row.cluster] ?? {
                personId: '',
                faceTrackId: '',
                confirmed: false,
              };
              const faceTrack = tracks.find((track) => track.id === draft.faceTrackId);
              const rowError = rowErrors[row.cluster];
              return (
                <Card key={row.cluster} variant="bordered" padding="none">
                  <CardHeader
                    title={speakerLabel(row.cluster)}
                    description={`${row.turn_count} turn(s) · ${formatDuration(row.duration_s)}`}
                    actions={
                      <Badge
                        variant={
                          row.match_id === null
                            ? 'neutral'
                            : row.confirmed
                              ? 'success'
                              : 'warning'
                        }
                      >
                        {row.match_id === null
                          ? 'Unmapped'
                          : row.confirmed
                            ? 'Confirmed'
                            : 'Suggestion'}
                      </Badge>
                    }
                  />
                  <CardBody>
                    <div className="space-y-3">
                      <Field label="Person" hint="Only a confirmed person is exported.">
                        <Combobox
                          options={personOptions}
                          value={draft.personId}
                          onChange={(value) =>
                            updateDraft(row.cluster, {
                              personId: value,
                              confirmed: value ? draft.confirmed : false,
                            })
                          }
                          placeholder="Choose a person"
                          searchable
                        />
                      </Field>
                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => openNewPerson(row.cluster)}
                        >
                          <UserPlus size={15} /> Create person
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={rows.length < 2}
                          onClick={() => openMerge(row.cluster)}
                        >
                          Merge
                        </Button>
                      </div>

                      <div className="grid grid-cols-[64px_minmax(0,1fr)] items-end gap-3">
                        <div className="h-16 w-16 overflow-hidden rounded-lg border border-border bg-bg-muted">
                          {faceTrack ? (
                            failedThumbs[faceTrack.id] ? (
                              <div className="flex h-full items-center justify-center text-fg-subtle">
                                <ImageOff size={18} />
                              </div>
                            ) : (
                              <img
                                src={api.faceThumbUrl(faceTrack.id)}
                                alt={`Face ${faceTrack.cluster}`}
                                className="h-full w-full object-cover"
                                onError={() =>
                                  setFailedThumbs((current) => ({
                                    ...current,
                                    [faceTrack.id]: true,
                                  }))
                                }
                              />
                            )
                          ) : (
                            <div className="flex h-full items-center justify-center text-fg-subtle">
                              <ImageOff size={18} />
                            </div>
                          )}
                        </div>
                        <Field label="Face track" hint="Optional; must belong to this episode.">
                          <Select
                            value={draft.faceTrackId}
                            onChange={(event) =>
                              updateDraft(row.cluster, {
                                faceTrackId: event.target.value,
                              })
                            }
                          >
                            <option value="">No face track</option>
                            {tracks.map((track) => (
                              <option key={track.id} value={track.id}>
                                {track.cluster} · {formatDuration(track.start_s)}
                              </option>
                            ))}
                          </Select>
                        </Field>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <label className="flex items-center gap-2 text-sm text-fg-muted">
                          <Switch
                            checked={draft.confirmed}
                            disabled={!draft.personId}
                            onCheckedChange={(checked) =>
                              updateDraft(row.cluster, { confirmed: checked })
                            }
                          />
                          Confirm mapping
                        </label>
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="secondary"
                            disabled={!draft.personId || enrolling !== null}
                            loading={enrolling === row.cluster}
                            onClick={() => void enroll(row.cluster)}
                          >
                            Enroll voice
                          </Button>
                          <Button
                            size="sm"
                            loading={saving === row.cluster}
                            disabled={saving !== null}
                            onClick={() => void save(row.cluster)}
                          >
                            Save
                          </Button>
                        </div>
                      </div>

                      {rowError ? (
                        <p role="alert" className="text-sm text-danger-700">
                          {rowError}
                        </p>
                      ) : null}
                    </div>
                  </CardBody>
                </Card>
              );
            })}
          </div>
        </div>
      )}

      <Dialog
        open={newPersonFor !== null}
        onOpenChange={(next) => {
          if (!next) setNewPersonFor(null);
        }}
        title="Create person"
        description="Add this detected speaker to the show roster."
        footer={
          <>
            <Button variant="secondary" onClick={() => setNewPersonFor(null)}>
              Cancel
            </Button>
            <Button loading={creating} onClick={() => void createPerson()}>
              Create person
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <Field label="Name">
            <Input
              value={newName}
              onChange={(event) => setNewName(event.target.value)}
              placeholder="Speaker name"
            />
          </Field>
          <Field label="Role" hint="Optional, e.g. host or guest.">
            <Input
              value={newRole}
              onChange={(event) => setNewRole(event.target.value)}
              placeholder="host"
            />
          </Field>
          {newError ? (
            <p role="alert" className="text-sm text-danger-700">
              {newError}
            </p>
          ) : null}
        </div>
      </Dialog>

      <Dialog
        open={mergeFrom !== null}
        onOpenChange={(next) => {
          if (!next) setMergeFrom(null);
        }}
        title="Merge speakers"
        description="Move every turn from this speaker into another detected speaker."
        footer={
          <>
            <Button variant="secondary" onClick={() => setMergeFrom(null)}>
              Cancel
            </Button>
            <Button
              loading={merging}
              disabled={!mergeInto}
              onClick={() => void merge()}
            >
              Merge
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <Field
            label="Move turns into"
            hint="The chosen speaker keeps its name and confirmed mapping."
          >
            <Select
              value={mergeInto}
              onChange={(event) => setMergeInto(event.target.value)}
            >
              {rows
                .filter((row) => row.cluster !== mergeFrom)
                .map((row) => (
                  <option key={row.cluster} value={row.cluster}>
                    {speakerLabel(row.cluster)}
                  </option>
                ))}
            </Select>
          </Field>
          {mergeError ? (
            <p role="alert" className="text-sm text-danger-700">
              {mergeError}
            </p>
          ) : null}
        </div>
      </Dialog>
    </PageLayout>
  );
}
