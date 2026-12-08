import { useCallback, useEffect, useState } from 'react';
import { Mic, ScanFace } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import {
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
import type {
  EpisodeDetail,
  FaceTrack,
  MatchOverview,
  Person,
  Voiceprint,
} from '../api/types';
import { useEpisodeJobs } from '../features/timeline/useEpisodeJobs';
import { buildSubjects, clearedSubject } from '../features/review/review';
import type { ReviewDraft, Subject } from '../features/review/types';
import { CaseHeader } from '../features/review/CaseHeader';
import { SubjectQueue } from '../features/review/SubjectQueue';
import { SubjectSheet } from '../features/review/SubjectSheet';
import '../features/review/case-file.css';

const EMPTY_DRAFT: ReviewDraft = { personId: '', faceTrackId: '' };

function draftFromRow(row: MatchOverview): ReviewDraft {
  return { personId: row.person_id ?? '', faceTrackId: row.face_track_id ?? '' };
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
  // Voiceprints are fetched lazily by the voice exhibit and cached per person.
  const [voiceprintsByPerson, setVoiceprintsByPerson] = useState<
    Record<string, Voiceprint[] | undefined>
  >({});
  const [selectedCluster, setSelectedCluster] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const { jobs, refresh: refreshJobs } = useEpisodeJobs(id);

  const load = async () => {
    if (!id) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const detail = await api.getEpisode(id);
      const [show, matches, peoplePage, trackPage, turns] = await Promise.all([
        api.getShow(detail.show_id),
        api.listMatches(id),
        api.listPeople(detail.show_id),
        api.listTracks(id),
        api.listAllTurns(id),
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
      setDrafts(nextDrafts);
      setSelectedCluster((current) => {
        if (current && nextSubjects.some((subject) => subject.cluster === current)) {
          return current;
        }
        const firstUncleared = nextSubjects.find(
          (subject) => !clearedSubject(subject),
        );
        return (firstUncleared ?? nextSubjects[0])?.cluster ?? null;
      });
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
    // Reload the case file when an analysis job finishes while this page is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [completedJobs]);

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

  /** Merge a patch into one subject's unsaved draft; Task 7 stamps it. */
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
  const dirty = subjects.some((subject) => {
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
  const voiceCount = subjects.filter((subject) => subject.voiceprint).length;

  const blockers: string[] = [];
  if (clearedCount < subjects.length) {
    blockers.push(`${subjects.length - clearedCount} subject(s) still need clearance`);
  }
  if (dirty) blockers.push('unsaved draft changes');
  const disabledReason =
    blockers.length > 0 ? `Export blocked: ${blockers.join(' and ')}.` : null;

  const selected = subjects.find((subject) => subject.cluster === selectedCluster) ?? null;
  const selectedPersonName =
    selected?.personName ??
    (selected?.personId
      ? (people.find((person) => person.id === selected.personId)?.name ?? null)
      : null);
  const selectedDraft = selected
    ? (drafts[selected.cluster] ?? EMPTY_DRAFT)
    : EMPTY_DRAFT;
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
  const exportJob = jobs.find((job) => job.kind === 'export_labels');

  return (
    <PageLayout
      title="Identity review"
      subtitle={
        episode ? (
          episode.title || 'Episode'
        ) : (
          id || 'Unknown episode'
        )
      }
      maxWidth="xl"
      icon={<ScanFace className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: 'Show', to: episode ? `/shows/${episode.show_id}` : '/shows' },
            { label: episode?.title || id || 'Episode', to: `/episodes/${id}` },
            { label: 'Identity review' },
          ]}
        />
      }
      actions={
        <Link className="text-sm text-accent-600 hover:underline" to={`/episodes/${id}`}>
          Timeline
        </Link>
      }
    >
      {loading ? (
        <Loading label="Loading case file…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : !episode ? null : (
        <div className="space-y-4">
          {exportError ? (
            <p role="alert" className="text-sm text-danger-700">
              {exportError}
            </p>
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

          {subjects.length === 0 ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <EmptyState
                  title="No subjects yet"
                  description="Analysis creates one subject per detected speaker. Run diarization, then name each subject and attach its face and voice evidence."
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
                <div className="lg:col-span-1">
                  <SubjectQueue
                    subjects={subjects}
                    selectedCluster={selectedCluster}
                    onSelect={setSelectedCluster}
                  />
                </div>
                <div className="lg:col-span-3">
                  {selected ? (
                    <SubjectSheet
                      subject={{ ...selected, personName: selectedPersonName }}
                      draft={selectedDraft}
                      tracks={tracks}
                      sources={episode.sources}
                      episodeId={episode.id}
                      episodeDurationS={episode.duration_s ?? 0}
                      voiceprints={selectedVoiceprints}
                      voiceOnFile={voiceOnFile}
                      onFaceChange={(trackId) =>
                        updateDraft(selected.cluster, { faceTrackId: trackId })
                      }
                      onVoiceprintsChange={handleVoiceprintsChange}
                    />
                  ) : null}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </PageLayout>
  );
}
