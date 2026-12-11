import { useCallback, useEffect, useState } from 'react';
import { Mic, ScanFace } from 'lucide-react';
import { useParams } from 'react-router-dom';
import {
  Alert,
  Breadcrumbs,
  Card,
  CardBody,
  EmptyState,
  ErrorState,
  Loading,
  PageLayout,
  cn,
} from '@ui';
import { api } from '../api/client';
import { operatorMessage } from '../api/errors';
import { jobStatusLabel } from '../api/format';
import type {
  EpisodeDetail,
  FaceTrack,
  IdentitySuggestions,
  MatchOverview,
  Person,
  Voiceprint,
} from '../api/types';
import { useEpisodeJobs } from '../features/timeline/useEpisodeJobs';
import {
  buildSubjects,
  clearedSubject,
  isDraftDirty,
  micSourceFor,
  nextSelectedCluster,
} from '../features/review/review';
import type { ReviewDraft, Subject } from '../features/review/types';
import { CaseHeader } from '../features/review/CaseHeader';
import { MergeDialog } from '../features/review/MergeDialog';
import { SplitDialog } from '../features/review/SplitDialog';
import { SubjectQueue } from '../features/review/SubjectQueue';
import { SubjectSheet } from '../features/review/SubjectSheet';
import '../features/review/case-file.css';

const EMPTY_DRAFT: ReviewDraft = { personId: '', faceTrackId: '' };

function draftFromRow(row: MatchOverview): ReviewDraft {
  return { personId: row.person_id ?? '', faceTrackId: row.face_track_id ?? '' };
}

function subjectName(subject: Subject): string {
  return subject.personName ?? subject.code;
}

interface LoadOptions {
  /** Rotate the selection to the next uncleared subject after this cluster. */
  after?: string;
  /** Keep dirty drafts for other clusters across a write-triggered reload. */
  preserveDrafts?: boolean;
  /** Reload in place instead of replacing the page with the loading state. */
  quiet?: boolean;
}

export function MappingPage() {
  const { id = '' } = useParams<{ id: string }>();
  const [episode, setEpisode] = useState<EpisodeDetail | null>(null);
  const [showName, setShowName] = useState('');
  const [subjects, setSubjects] = useState<Subject[]>([]);
  const [rows, setRows] = useState<MatchOverview[]>([]);
  // The roster is loaded with the case file and consumed by the identity panel.
  const [people, setPeople] = useState<Person[]>([]);
  const [tracks, setTracks] = useState<FaceTrack[]>([]);
  const [drafts, setDrafts] = useState<Record<string, ReviewDraft>>({});
  // Advisory identity suggestions; a failed read only marks them unavailable.
  const [suggestions, setSuggestions] = useState<IdentitySuggestions | null>(
    null,
  );
  const [suggestionsUnavailable, setSuggestionsUnavailable] = useState(false);
  // Dismissals live for the page session (not localStorage), keyed by cluster
  // and reset when the episode changes.
  const [dismissedClusters, setDismissedClusters] = useState<Set<string>>(
    new Set(),
  );
  // Voiceprints are fetched lazily by the voice exhibit and cached per person.
  const [voiceprintsByPerson, setVoiceprintsByPerson] = useState<
    Record<string, Voiceprint[] | undefined>
  >({});
  const [selectedCluster, setSelectedCluster] = useState<string | null>(null);
  const [savingCluster, setSavingCluster] = useState<string | null>(null);
  const [stampError, setStampError] = useState<{
    cluster: string;
    message: string;
  } | null>(null);
  const [mergeOpen, setMergeOpen] = useState(false);
  const [splitOpen, setSplitOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  // One polite live region announces write outcomes; the inline messages stay
  // visual so a screen reader hears each outcome exactly once. The nonce makes
  // every announcement a fresh render even when the message repeats, so an
  // identical consecutive failure is announced again instead of bailing out.
  const [announcement, setAnnouncement] = useState<{
    message: string;
    nonce: number;
  } | null>(null);
  const announce = (message: string) => {
    setAnnouncement((current) => ({
      message,
      nonce: (current?.nonce ?? 0) + 1,
    }));
  };
  const { jobs, refresh: refreshJobs } = useEpisodeJobs(id);

  // Resolves to the subjects just loaded (undefined when the load failed
  // or there is no episode), so write handlers can name a subject from
  // fresh state instead of the stale closure.
  const load = async (options: LoadOptions = {}): Promise<Subject[] | undefined> => {
    if (!id) {
      setLoading(false);
      return undefined;
    }
    if (!options.quiet) setLoading(true);
    setError(null);
    try {
      const detail = await api.getEpisode(id);
      const [show, matches, peoplePage, trackPage, turns, suggestionResult] =
        await Promise.all([
          api.getShow(detail.show_id),
          api.listMatches(id),
          api.listPeople(detail.show_id),
          api.listTracks(id),
          api.listAllTurns(id),
          // Suggestions are advisory: a failed read must not blank the case
          // file or block stamping, so it settles into its own state.
          api.getIdentitySuggestions(id).then(
            (value) => ({ ok: true as const, value }),
            () => ({ ok: false as const }),
          ),
        ]);

      const nextSubjects = buildSubjects({
        episode: detail,
        matches,
        tracks: trackPage.items,
        turns,
      });
      const nextDrafts = Object.fromEntries(
        matches.map((row) => [row.cluster, draftFromRow(row)]),
      );

      setEpisode(detail);
      setShowName(show.name);
      setRows(matches);
      setPeople(peoplePage.items);
      setTracks(trackPage.items);
      setSubjects(nextSubjects);
      if (suggestionResult.ok) {
        setSuggestions(suggestionResult.value);
        setSuggestionsUnavailable(false);
      } else {
        setSuggestions(null);
        setSuggestionsUnavailable(true);
      }
      setDrafts((currentDrafts) => {
        if (!options.preserveDrafts) return nextDrafts;
        // A stamp/withdraw/merge reload must not silently discard edits the
        // user has pending on other subjects, including clusters that have
        // turns but no match row yet (they are absent from `nextDrafts`).
        const preserved = { ...nextDrafts };
        const previousRows = new Map(rows.map((row) => [row.cluster, row]));
        const liveClusters = new Set(
          nextSubjects.map((subject) => subject.cluster),
        );
        for (const [cluster, draft] of Object.entries(currentDrafts)) {
          if (!liveClusters.has(cluster)) continue;
          const row = previousRows.get(cluster);
          const edited =
            draft.personId !== (row?.person_id ?? '') ||
            draft.faceTrackId !== (row?.face_track_id ?? '');
          if (edited) preserved[cluster] = draft;
        }
        return preserved;
      });
      setSelectedCluster((current) =>
        nextSelectedCluster(nextSubjects, current, options.after),
      );
      return nextSubjects;
    } catch (err) {
      setError(err);
      return undefined;
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    // A new episode is a new review session: dismissals never leak across it.
    setDismissedClusters(new Set());
    void load();
  }, [id]);

  const completedJobs = jobs
    .filter((job) => job.status === 'succeeded')
    .map((job) => job.id)
    .join(',');
  useEffect(() => {
    if (completedJobs) void load();
    // Reload the case file when an analysis job finishes while this page is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [completedJobs]);

  const runExport = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await api.exportEpisode(id);
      await refreshJobs();
      announce('Label export started.');
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Could not start the export.';
      setExportError(message);
      announce(`Export failed: ${message}`);
    } finally {
      setExporting(false);
    }
  };

  /** Merge a patch into one subject's unsaved draft. */
  const updateDraft = (cluster: string, patch: Partial<ReviewDraft>) => {
    setDrafts((current) => ({
      ...current,
      [cluster]: { ...(current[cluster] ?? EMPTY_DRAFT), ...patch },
    }));
  };

  const handleVoiceprintsChange = useCallback(
    (personId: string, prints: Voiceprint[]) => {
      setVoiceprintsByPerson((current) => ({ ...current, [personId]: prints }));
    },
    [],
  );

  const rowByCluster = new Map(rows.map((row) => [row.cluster, row]));
  const dirtySubjects = subjects.filter((subject) => {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const row = rowByCluster.get(subject.cluster);
    return (
      draft.personId !== (row?.person_id ?? '') ||
      draft.faceTrackId !== (row?.face_track_id ?? '')
    );
  });
  const clearedCount = subjects.filter(clearedSubject).length;
  const faceCount = subjects.filter(
    (subject) => (drafts[subject.cluster]?.faceTrackId ?? '').length > 0,
  ).length;
  // Voices: a subject's draft person wins over its filed match; each person
  // counts once even when two subjects are tentatively the same person.
  const countedVoicePersons = new Set<string>();
  let voiceCount = 0;
  for (const subject of subjects) {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const personId = draft.personId || subject.personId || '';
    if (!personId || countedVoicePersons.has(personId)) continue;
    countedVoicePersons.add(personId);
    const cached = voiceprintsByPerson[personId];
    const hasVoice =
      cached !== undefined
        ? cached.length > 0
        : subject.personId === personId && subject.voiceprint;
    if (hasVoice) voiceCount += 1;
  }

  const incompleteSubjects = subjects.filter((subject) => !clearedSubject(subject));
  const blockers: string[] = [];
  if (incompleteSubjects.length > 0) {
    blockers.push(
      `${incompleteSubjects.length} of ${subjects.length} subjects not cleared (${incompleteSubjects.map(subjectName).join(', ')})`,
    );
  }
  if (dirtySubjects.length > 0) {
    blockers.push(
      `unsaved changes on ${dirtySubjects.map(subjectName).join(', ')}`,
    );
  }
  if (savingCluster) blockers.push('a stamp is in progress');
  const disabledReason =
    blockers.length > 0 ? `Export blocked: ${blockers.join('; ')}.` : null;

  const selected = subjects.find((subject) => subject.cluster === selectedCluster) ?? null;
  const selectedPersonName =
    selected?.personName ??
    (selected?.personId
      ? (people.find((person) => person.id === selected.personId)?.name ?? null)
      : null);
  const selectedDraft = selected
    ? (drafts[selected.cluster] ?? EMPTY_DRAFT)
    : EMPTY_DRAFT;
  const selectedDirty = selected
    ? isDraftDirty(selected, selectedDraft)
    : false;
  // Only the selected draft person's cache is shown; a fetch that has not
  // resolved yet falls back to the committed row's voiceprint so the gate
  // does not flicker on first render.
  const selectedVoiceprints = selectedDraft.personId
    ? voiceprintsByPerson[selectedDraft.personId]
    : undefined;
  const voiceOnFile = selectedDraft.personId
    ? selectedVoiceprints !== undefined
      ? selectedVoiceprints.length > 0
      : selected?.personId === selectedDraft.personId && selected.voiceprint === true
    : false;
  const canEnroll = selected
    ? micSourceFor(episode?.sources ?? [], selected.cluster) !== null
    : false;
  // One save slot: while any stamp/withdraw is in flight the sheet stays busy
  // even after the user switches subjects, so a second save cannot start.
  const savingAny = savingCluster !== null;
  const selectedError =
    stampError && stampError.cluster === selectedCluster ? stampError.message : null;
  const exportJob = jobs.find((job) => job.kind === 'export_labels');

  // A stale error must not follow the user to another subject or draft.
  useEffect(() => {
    setStampError(null);
  }, [selectedCluster, selectedDraft.personId, selectedDraft.faceTrackId]);

  const stamp = async () => {
    if (!selected || savingCluster) return;
    const draft = drafts[selected.cluster] ?? EMPTY_DRAFT;
    const personId = draft.personId.trim();
    const faceTrackId = draft.faceTrackId.trim();
    if (!personId || !faceTrackId || (!voiceOnFile && !canEnroll)) return;
    const cluster = selected.cluster;
    const name = subjectName(selected);
    setSavingCluster(cluster);
    setStampError(null);
    try {
      // Voice evidence is created before the match is confirmed: a failed
      // enrollment must abort the confirmation.
      if (!voiceOnFile) {
        await api.enrollVoice(personId, id, cluster);
        try {
          const prints = await api.listVoiceprints(personId);
          handleVoiceprintsChange(personId, prints);
        } catch {
          // The enrollment itself succeeded, so a failed refresh must not
          // abort the confirmation. Drop the cached list; the reload below
          // reads the voiceprint flag from the match overview instead.
          setVoiceprintsByPerson((current) => {
            if (!(personId in current)) return current;
            const next = { ...current };
            delete next[personId];
            return next;
          });
        }
      }
      await api.upsertMatch(id, {
        cluster,
        person_id: personId,
        face_track_id: faceTrackId,
        confirmed: true,
      });
      await load({ after: cluster, preserveDrafts: true, quiet: true });
      announce(`${name} stamped.`);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Could not stamp the identity.';
      setStampError({ cluster, message });
      announce(`Stamp failed for ${name}: ${message}`);
    } finally {
      setSavingCluster(null);
    }
  };

  const withdraw = async () => {
    if (!selected || savingCluster) return;
    const cluster = selected.cluster;
    const name = subjectName(selected);
    setSavingCluster(cluster);
    setStampError(null);
    try {
      await api.upsertMatch(id, {
        cluster,
        person_id: selected.personId,
        face_track_id: selected.faceTrackId,
        confirmed: false,
      });
      await load({ preserveDrafts: true, quiet: true });
      announce(`Stamp withdrawn for ${name}.`);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Could not withdraw the stamp.';
      setStampError({ cluster, message });
      announce(`Withdraw failed for ${name}: ${message}`);
    } finally {
      setSavingCluster(null);
    }
  };

  const handleMerged = async (intoCluster: string) => {
    setMergeOpen(false);
    await load({ preserveDrafts: true, quiet: true });
    setSelectedCluster(intoCluster);
  };

  const handleSplit = async (newCluster: string) => {
    setSplitOpen(false);
    const nextSubjects = await load({ preserveDrafts: true, quiet: true });
    setSelectedCluster(newCluster);
    const newSubject = nextSubjects?.find(
      (subject) => subject.cluster === newCluster,
    );
    announce(
      newSubject ? `Subject split into ${newSubject.code}.` : 'Subject split.',
    );
  };

  return (
    <PageLayout
      title="Identity review"
      subtitle={episode ? episode.title || 'Episode' : 'Episode'}
      maxWidth="xl"
      icon={<ScanFace className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: 'Show', to: episode ? `/shows/${episode.show_id}` : '/shows' },
            { label: episode?.title || 'Episode', to: `/episodes/${id}` },
            { label: 'Identity review' },
          ]}
        />
      }
    >
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        aria-label="Review updates"
        className="sr-only"
      >
        {announcement ? (
          <span key={announcement.nonce}>{announcement.message}</span>
        ) : null}
      </div>
      {loading ? (
        <Loading label="Loading case file…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : !episode ? null : (
        <div className="space-y-4">
          {exportError ? (
            <Alert variant="danger">{exportError}</Alert>
          ) : null}

          {exportJob ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span className="font-medium text-fg">Label export</span>
                  <span
                    className={
                      exportJob.status === 'failed' ? 'text-danger-700' : 'text-fg-muted'
                    }
                  >
                    {jobStatusLabel(exportJob.status)} · {Math.round(exportJob.progress * 100)}%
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
                {exportJob.status === 'failed' && exportJob.message ? (
                  <p className="mt-1 truncate text-xs text-fg-muted">
                    {operatorMessage(exportJob.message)}
                  </p>
                ) : null}
              </CardBody>
            </Card>
          ) : null}

          {subjects.length === 0 ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <EmptyState
                  title="No subjects yet"
                  description="Run diarization on the episode to create subjects."
                  icon={<Mic size={28} />}
                />
              </CardBody>
            </Card>
          ) : (
            <div className="case-file">
              <CaseHeader
                episode={episode}
                showName={showName}
                subjects={subjects}
                clearedCount={clearedCount}
                faceCount={faceCount}
                voiceCount={voiceCount}
                disabledReason={disabledReason}
                exporting={exporting}
                onExport={() => void runExport()}
              />

              <div className="mt-4 grid gap-4 lg:grid-cols-4">
                <div className="min-w-0 lg:col-span-1">
                  <SubjectQueue
                    subjects={subjects}
                    selectedCluster={selectedCluster}
                    onSelect={setSelectedCluster}
                  />
                </div>
                <div className="min-w-0 lg:col-span-3">
                  {selected ? (
                    <SubjectSheet
                      subject={{ ...selected, personName: selectedPersonName }}
                      draft={selectedDraft}
                      dirty={selectedDirty}
                      people={people}
                      showId={episode.show_id}
                      tracks={tracks}
                      sources={episode.sources}
                      episodeId={episode.id}
                      episodeDurationS={episode.duration_s ?? 0}
                      voiceprints={selectedVoiceprints}
                      voiceOnFile={voiceOnFile}
                      canEnroll={canEnroll}
                      suggestions={suggestions}
                      suggestionsUnavailable={suggestionsUnavailable}
                      suggestionsDismissed={dismissedClusters.has(
                        selected.cluster,
                      )}
                      saving={savingAny}
                      stampError={selectedError}
                      onPersonChange={(personId) =>
                        updateDraft(selected.cluster, { personId })
                      }
                      onPeopleChange={setPeople}
                      onFaceChange={(trackId) =>
                        updateDraft(selected.cluster, { faceTrackId: trackId })
                      }
                      onDismissSuggestions={() =>
                        setDismissedClusters(
                          (current) => new Set(current).add(selected.cluster),
                        )
                      }
                      onOpenMerge={() => setMergeOpen(true)}
                      onOpenSplit={() => setSplitOpen(true)}
                      onStamp={() => void stamp()}
                      onWithdraw={() => void withdraw()}
                      onVoiceprintsChange={handleVoiceprintsChange}
                    />
                  ) : null}
                </div>
              </div>

              {selected ? (
                <MergeDialog
                  open={mergeOpen}
                  episodeId={id}
                  subjects={subjects}
                  currentCluster={selected.cluster}
                  onOpenChange={setMergeOpen}
                  onMerged={(intoCluster) => void handleMerged(intoCluster)}
                />
              ) : null}
              {selected ? (
                <SplitDialog
                  open={splitOpen}
                  episodeId={id}
                  subject={selected}
                  onOpenChange={setSplitOpen}
                  onSplit={(newCluster) => void handleSplit(newCluster)}
                />
              ) : null}
            </div>
          )}
        </div>
      )}
    </PageLayout>
  );
}
