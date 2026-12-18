import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Breadcrumbs,
  Card,
  CardBody,
  cn,
  EmptyState,
  ErrorState,
  Loading,
  PageLayout,
} from "@ui";
import { Mic, ScanFace } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import {
  api,
  type CarryoverConfirmInput,
  type CarryoverSelectionInput,
  type FaceClusterAssignInput,
  type MatchUpsertInput,
} from "../api/client";
import { operatorMessage } from "../api/errors";
import { jobStatusLabel } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { FaceCluster, Voiceprint } from "../api/types";
import { EMPTY_DRAFT, useMappingCaseFile } from "../features/mapping/useMappingCaseFile";
import { CarryoverPanel } from "../features/review/CarryoverPanel";
import { CaseHeader } from "../features/review/CaseHeader";
import { FaceClusterQueue } from "../features/review/FaceClusterQueue";
import { FaceClusterSheet } from "../features/review/FaceClusterSheet";
import { MergeDialog } from "../features/review/MergeDialog";
import {
  clearedSubject,
  draftPersonHasFace,
  faceClusterLabel,
  isDraftDirty,
  micSourceFor,
  personsWithFaceEvidence,
  subjectMicLabel,
} from "../features/review/review";
import { SpeakerAuditSection } from "../features/review/SpeakerAudit";
import { SplitDialog } from "../features/review/SplitDialog";
import { SubjectQueue } from "../features/review/SubjectQueue";
import { SubjectSheet } from "../features/review/SubjectSheet";
import type { Subject } from "../features/review/types";
import { UnattributedTurnsSection } from "../features/review/UnattributedTurns";
import { useEpisodeJobs } from "../features/timeline/useEpisodeJobs";
import "../features/review/case-file.css";

function subjectName(subject: Subject): string {
  return subject.personName ?? subjectMicLabel(subject) ?? subject.code;
}

export function MappingPage() {
  const { id = "" } = useParams<{ id: string }>();
  // Page-local UI state only: write slots, page errors, dialogs, announcements.
  const [savingFace, setSavingFace] = useState(false);
  // Carry-over confirm failures are page-local; the preview read itself is a query.
  const [carryoverError, setCarryoverError] = useState<string | null>(null);
  const [savingCarryover, setSavingCarryover] = useState(false);
  const [faceError, setFaceError] = useState<{
    key: string;
    message: string;
  } | null>(null);
  const [savingCluster, setSavingCluster] = useState<string | null>(null);
  const [stampError, setStampError] = useState<{
    cluster: string;
    message: string;
  } | null>(null);
  const [mergeOpen, setMergeOpen] = useState(false);
  const [splitOpen, setSplitOpen] = useState(false);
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
  const completedJobs = jobs
    .filter((job) => job.status === "succeeded")
    .map((job) => job.id)
    .join(",");
  const queryClient = useQueryClient();
  const {
    episode,
    showName,
    rows,
    people,
    tracks,
    subjects,
    suggestions,
    suggestionsUnavailable,
    faceOverview,
    faceUnavailable,
    faceClusters,
    seedProposals,
    carryoverPreview,
    coreLoading,
    coreError,
    drafts,
    dismissedClusters,
    selectedCluster,
    selectedFaceKey,
    attributionRefreshKey,
    load,
    updateDraft,
    selectSubject,
    selectFaceCluster: selectFaceClusterInHook,
    setDismissedClusters,
    setSelectedCluster,
    setSelectedFaceKey,
  } = useMappingCaseFile(id, completedJobs);

  const exportMut = useMutation({ mutationFn: () => api.exportEpisode(id) });
  const enrollVoiceMut = useMutation({
    mutationFn: (vars: { personId: string; cluster: string }) =>
      api.enrollVoice(vars.personId, id, vars.cluster),
  });
  const upsertMatchMut = useMutation({
    mutationFn: (input: MatchUpsertInput) => api.upsertMatch(id, input),
  });
  const confirmCarryoverMut = useMutation({
    mutationFn: (input: CarryoverConfirmInput) => api.confirmCarryover(id, input),
  });
  const mergeFaceMut = useMutation({
    mutationFn: (vars: { fromKey: string; intoKey: string }) =>
      api.mergeFaceClusters(id, vars.fromKey, vars.intoKey),
  });
  const assignFaceMut = useMutation({
    mutationFn: (vars: { clusterKey: string; input: FaceClusterAssignInput }) =>
      api.assignFaceCluster(id, vars.clusterKey, vars.input),
  });
  const enrolFaceMut = useMutation({
    mutationFn: (vars: { clusterKey: string; personId: string }) =>
      api.enrolFaceExemplar(id, vars.clusterKey, vars.personId),
  });
  const fitFaceMut = useMutation({ mutationFn: () => api.fitFaceAutoAssign(id) });
  const runFaceMut = useMutation({ mutationFn: () => api.runFaceAutoAssign(id) });
  const excludeTrackMut = useMutation({
    mutationFn: (vars: { trackId: string; excluded: boolean }) =>
      api.setFaceTrackExcluded(id, vars.trackId, vars.excluded),
  });

  // Page-local write errors belong to the previous episode's sheet.
  useEffect(() => {
    setFaceError(null);
    setCarryoverError(null);
  }, [id]);

  const runExport = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await exportMut.mutateAsync();
      await refreshJobs();
      announce("Label export started.");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not start the export.";
      setExportError(message);
      announce(`Export failed: ${message}`);
    } finally {
      setExporting(false);
    }
  };

  // Selecting one kind of file replaces the other kind's sheet.
  const selectFaceCluster = (key: string) => {
    setFaceError(null);
    selectFaceClusterInHook(key);
  };

  const handleVoiceprintsChange = useCallback(
    (personId: string, prints: Voiceprint[]) => {
      queryClient.setQueryData<Voiceprint[]>(QUERY_KEYS.people.voiceprints(personId), prints);
    },
    [queryClient],
  );

  const rowByCluster = new Map(rows.map((row) => [row.cluster, row]));
  const dirtySubjects = subjects.filter((subject) => {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const row = rowByCluster.get(subject.cluster);
    return (
      draft.personId !== (row?.person_id ?? "") || draft.faceTrackId !== (row?.face_track_id ?? "")
    );
  });
  const clearedCount = subjects.filter(clearedSubject).length;
  // Faces count people with face evidence (filed subjects plus confirmed
  // face-cluster assignments), each person once.
  const faceCount = personsWithFaceEvidence(subjects, faceClusters).size;
  // Voices: a subject's draft person wins over its filed match; each person
  // counts once even when two subjects are tentatively the same person.
  const countedVoicePersons = new Set<string>();
  let voiceCount = 0;
  for (const subject of subjects) {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const personId = draft.personId || subject.personId || "";
    if (!personId || countedVoicePersons.has(personId)) continue;
    countedVoicePersons.add(personId);
    const cached = queryClient.getQueryData<Voiceprint[]>(QUERY_KEYS.people.voiceprints(personId));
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
      `${incompleteSubjects.length} of ${subjects.length} subjects not cleared (${incompleteSubjects.map(subjectName).join(", ")})`,
    );
  }
  if (dirtySubjects.length > 0) {
    blockers.push(`unsaved changes on ${dirtySubjects.map(subjectName).join(", ")}`);
  }
  if (savingCluster) blockers.push("a stamp is in progress");
  const disabledReason = blockers.length > 0 ? `Export blocked: ${blockers.join("; ")}.` : null;

  const selected = subjects.find((subject) => subject.cluster === selectedCluster) ?? null;
  const selectedPersonName =
    selected?.personName ??
    (selected?.personId
      ? (people.find((person) => person.id === selected.personId)?.name ?? null)
      : null);
  const selectedDraft = selected ? (drafts[selected.cluster] ?? EMPTY_DRAFT) : EMPTY_DRAFT;
  const selectedDirty = selected ? isDraftDirty(selected, selectedDraft) : false;
  // Only the selected draft person's cache is shown; a fetch that has not
  // resolved yet falls back to the committed row's voiceprint so the gate
  // does not flicker on first render.
  const selectedVoiceprintsQuery = useQuery({
    queryKey: QUERY_KEYS.people.voiceprints(selectedDraft.personId),
    queryFn: ({ signal }) => api.listVoiceprints(selectedDraft.personId, signal),
    enabled: Boolean(selectedDraft.personId),
    retry: false,
  });
  const selectedVoiceprints = selectedDraft.personId ? selectedVoiceprintsQuery.data : undefined;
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
  const savingAny = savingCluster !== null || savingFace || savingCarryover;
  const selectedError =
    stampError && stampError.cluster === selectedCluster ? stampError.message : null;
  const selectedFaceReady = selected
    ? draftPersonHasFace(selected, selectedDraft.personId, faceClusters)
    : false;
  const selectedFace = faceClusters.find((cluster) => cluster.key === selectedFaceKey) ?? null;
  const selectedFaceError =
    faceError && selectedFace && faceError.key === selectedFace.key ? faceError.message : null;
  const exportJob = jobs.find((job) => job.kind === "export_labels");

  // A stale error must not follow the user to another subject or draft.
  useEffect(() => {
    setStampError(null);
  }, [selectedCluster, selectedDraft.personId, selectedDraft.faceTrackId]);

  const stamp = async () => {
    if (!selected || savingCluster || savingFace) return;
    const draft = drafts[selected.cluster] ?? EMPTY_DRAFT;
    const personId = draft.personId.trim();
    // Voice stamps separately from face: no face pick is required, and any
    // legacy face_track_id on the filed row is preserved untouched.
    const faceTrackId = draft.faceTrackId.trim() || selected.faceTrackId || "";
    if (!personId || (!voiceOnFile && !canEnroll)) return;
    const cluster = selected.cluster;
    const name = subjectName(selected);
    setSavingCluster(cluster);
    setStampError(null);
    try {
      // Voice evidence is created before the match is confirmed: a failed
      // enrollment must abort the confirmation.
      if (!voiceOnFile) {
        await enrollVoiceMut.mutateAsync({ personId, cluster });
        try {
          await queryClient.refetchQueries({
            queryKey: QUERY_KEYS.people.voiceprints(personId),
            exact: true,
            type: "all",
          });
          const prints = queryClient.getQueryData<Voiceprint[]>(
            QUERY_KEYS.people.voiceprints(personId),
          );
          if (!prints) throw new Error("Voiceprint refresh returned no data.");
          handleVoiceprintsChange(personId, prints);
        } catch {
          // The enrollment itself succeeded, so a failed refresh must not
          // abort the confirmation. Drop the cached list; the reload below
          // reads the voiceprint flag from the match overview instead.
          queryClient.removeQueries({
            queryKey: QUERY_KEYS.people.voiceprints(personId),
            exact: true,
          });
        }
      }
      await upsertMatchMut.mutateAsync({
        cluster,
        person_id: personId,
        face_track_id: faceTrackId || null,
        confirmed: true,
      });
      await load({ after: cluster, preserveDrafts: true, quiet: true });
      announce(`${name} stamped.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not stamp the identity.";
      setStampError({ cluster, message });
      announce(`Stamp failed for ${name}: ${message}`);
    } finally {
      setSavingCluster(null);
    }
  };

  const withdraw = async () => {
    if (!selected || savingCluster || savingFace) return;
    const cluster = selected.cluster;
    const name = subjectName(selected);
    setSavingCluster(cluster);
    setStampError(null);
    try {
      await upsertMatchMut.mutateAsync({
        cluster,
        person_id: selected.personId,
        face_track_id: selected.faceTrackId,
        confirmed: false,
      });
      await load({ preserveDrafts: true, quiet: true });
      announce(`Stamp withdrawn for ${name}.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not withdraw the stamp.";
      setStampError({ cluster, message });
      announce(`Withdraw failed for ${name}: ${message}`);
    } finally {
      setSavingCluster(null);
    }
  };

  const confirmCarryover = async (selections: CarryoverSelectionInput[]) => {
    if (savingCarryover || savingCluster || savingFace || selections.length === 0) return;
    setSavingCarryover(true);
    setCarryoverError(null);
    try {
      const result = await confirmCarryoverMut.mutateAsync({ attested: true, selections });
      const templateName = carryoverPreview?.template_episode_title ?? "the previous episode";
      await load({ preserveDrafts: true, quiet: true });
      announce(
        "Carried over " +
          result.matches.length +
          " mic mapping" +
          (result.matches.length === 1 ? "" : "s") +
          " from " +
          templateName +
          ".",
      );
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Could not confirm the carried-over mappings.";
      setCarryoverError(message);
      announce("Carry-over failed: " + message);
    } finally {
      setSavingCarryover(false);
    }
  };

  const handleMerged = async (intoCluster: string) => {
    setMergeOpen(false);
    await load({ preserveDrafts: true, quiet: true });
    setSelectedFaceKey(null);
    setSelectedCluster(intoCluster);
  };

  const handleSplit = async (newCluster: string) => {
    setSplitOpen(false);
    const nextSubjects = await load({ preserveDrafts: true, quiet: true });
    setSelectedFaceKey(null);
    setSelectedCluster(newCluster);
    const newSubject = nextSubjects?.find((subject) => subject.cluster === newCluster);
    announce(newSubject ? `Subject split into ${newSubject.code}.` : "Subject split.");
  };

  // --- Face-cluster writes (person assignment attaches separately) ---

  // Grouping dialogs already performed their write; the reload below runs
  // under the page save slot so no sheet action can race the renumbered keys.
  const handleFaceGroupingChanged = async (newKey: string | null, message: string) => {
    setSavingFace(true);
    try {
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: newKey,
      });
      announce(message);
    } finally {
      setSavingFace(false);
    }
  };

  /** One-click suggestion merge, through the same page save slot as every other face write. */
  const mergeFaceSuggestion = async (intoKey: string) => {
    if (!selectedFace || savingFace || savingCluster) return;
    const fromKey = selectedFace.key;
    setSavingFace(true);
    setFaceError(null);
    try {
      const result = await mergeFaceMut.mutateAsync({ fromKey, intoKey });
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: result.key,
      });
      announce(`Face clusters merged into ${faceClusterLabel(result.key)}.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not merge the face clusters.";
      setFaceError({ key: fromKey, message });
      announce(`Face cluster merge failed for ${faceClusterLabel(fromKey)}: ${message}`);
    } finally {
      setSavingFace(false);
    }
  };

  const stampFaceAssignment = async (personId: string) => {
    if (!selectedFace || savingFace || savingCluster) return;
    const key = selectedFace.key;
    const label = faceClusterLabel(key);
    const personName =
      people.find((person) => person.id === personId)?.name ?? "the selected person";
    setSavingFace(true);
    setFaceError(null);
    try {
      const result = await assignFaceMut.mutateAsync({
        clusterKey: key,
        input: { person_id: personId, confirmed: true },
      });
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: result.key,
      });
      announce(`Face cluster ${label} stamped to ${personName}.`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not stamp the face assignment.";
      setFaceError({ key, message });
      announce(`Face assignment failed for ${label}: ${message}`);
    } finally {
      setSavingFace(false);
    }
  };

  const withdrawFaceAssignment = async () => {
    if (!selectedFace || savingFace || savingCluster) return;
    const key = selectedFace.key;
    const label = faceClusterLabel(key);
    setSavingFace(true);
    setFaceError(null);
    try {
      const result = await assignFaceMut.mutateAsync({
        clusterKey: key,
        input: { person_id: null, confirmed: false },
      });
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: result.key,
      });
      announce(`Face assignment withdrawn for ${label}.`);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Could not withdraw the face assignment.";
      setFaceError({ key, message });
      announce(`Face assignment withdraw failed for ${label}: ${message}`);
    } finally {
      setSavingFace(false);
    }
  };

  const enrolFaceExemplar = async (personId: string) => {
    if (!selectedFace || savingFace || savingCluster) return;
    const key = selectedFace.key;
    const label = faceClusterLabel(key);
    const personName =
      people.find((person) => person.id === personId)?.name ?? "the selected person";
    setSavingFace(true);
    setFaceError(null);
    try {
      const result = await enrolFaceMut.mutateAsync({ clusterKey: key, personId });
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: result.cluster.key,
      });
      announce(
        result.faceprint_created
          ? "Enrolled " + label + " as exemplar for " + personName + "."
          : "Enrolled " + label + " as exemplar for " + personName + " (existing faceprint kept).",
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not enrol the exemplar.";
      setFaceError({ key, message });
      announce("Exemplar enrolment failed for " + label + ": " + message);
    } finally {
      setSavingFace(false);
    }
  };

  const enrolSeedProposal = async (personId: string, clusterKey: string) => {
    if (savingFace || savingCluster) return;
    const label = faceClusterLabel(clusterKey);
    const personName =
      people.find((person) => person.id === personId)?.name ?? "the selected person";
    setSavingFace(true);
    setFaceError(null);
    try {
      const result = await enrolFaceMut.mutateAsync({ clusterKey, personId });
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: result.cluster.key,
      });
      announce("Enrolled " + label + " as exemplar for " + personName + ".");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not enrol the exemplar.";
      setFaceError({ key: clusterKey, message });
      announce("Exemplar enrolment failed for " + label + ": " + message);
    } finally {
      setSavingFace(false);
    }
  };

  const runFaceAutoAssign = async () => {
    if (savingFace || savingCluster) return;
    setSavingFace(true);
    setFaceError(null);
    try {
      const fit = await fitFaceMut.mutateAsync();
      if (!fit.enabled) {
        await load({
          preserveDrafts: true,
          quiet: true,
          faceKeyAfter: selectedFaceKey,
        });
        announce("Auto-assign is disabled on the face model; fit updated, nothing assigned.");
        return;
      }
      const run = await runFaceMut.mutateAsync();
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: selectedFaceKey,
      });
      const assigned = run.results.filter((row) => row.route === "auto_assigned").length;
      const suggested = run.results.filter((row) => row.route === "suggest_only").length;
      const queued = run.results.filter((row) => row.route === "queued").length;
      announce(
        "Auto-assign: " +
          assigned +
          " assigned, " +
          suggested +
          " suggested only, " +
          queued +
          " left in review.",
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "Auto-assign failed.";
      announce("Auto-assign failed: " + message);
    } finally {
      setSavingFace(false);
    }
  };
  const excludeFaceTrack = async (trackId: string, excluded: boolean) => {
    if (savingFace || savingCluster) return;
    const current = selectedFace;
    setSavingFace(true);
    setFaceError(null);
    try {
      const overview = await excludeTrackMut.mutateAsync({ trackId, excluded });
      // Land on the cluster that still holds this sheet's remaining tracks
      // (keys are recomputed server-side, so match by membership, not key).
      // No remainder (sole track excluded) passes the explicit null sentinel
      // so load() clears the selection instead of retaining the stale key.
      let nextKey: string | null = null;
      if (current) {
        const remaining = current.track_ids.filter((track) => track !== trackId);
        let best: FaceCluster | undefined;
        let bestScore = 0;
        for (const candidate of overview.clusters) {
          const score = candidate.track_ids.filter((track) => remaining.includes(track)).length;
          if (score > bestScore) {
            best = candidate;
            bestScore = score;
          }
        }
        if (best && bestScore > 0) nextKey = best.key;
      }
      await load({
        preserveDrafts: true,
        quiet: true,
        faceKeyAfter: nextKey,
      });
      announce(excluded ? "Face track excluded." : "Face track re-included.");
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not update the face track.";
      if (current) setFaceError({ key: current.key, message });
      announce(`Face track update failed: ${message}`);
    } finally {
      setSavingFace(false);
    }
  };

  return (
    <PageLayout
      title="Identity review"
      subtitle={episode ? episode.title || "Episode" : "Episode"}
      maxWidth="xl"
      icon={<ScanFace className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: "Shows", to: "/shows" },
            {
              label: episode?.show_name ?? "Show",
              to: episode ? `/shows/${episode.show_id}` : "/shows",
            },
            {
              label: episode?.season_name ?? "Needs season",
              to: episode ? `/shows/${episode.show_id}` : "/shows",
            },
            { label: episode?.title || "Episode", to: `/episodes/${id}` },
            { label: "Identity review" },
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
        {announcement ? <span key={announcement.nonce}>{announcement.message}</span> : null}
      </div>
      {coreLoading ? (
        <Loading label="Loading case file…" />
      ) : coreError ? (
        <ErrorState error={coreError} onRetry={() => void load()} />
      ) : !episode ? null : (
        <div className="space-y-4">
          {exportError ? <Alert variant="danger">{exportError}</Alert> : null}

          {exportJob ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span className="font-medium text-fg">Label export</span>
                  <span
                    className={exportJob.status === "failed" ? "text-danger-700" : "text-fg-muted"}
                  >
                    {jobStatusLabel(exportJob.status)} · {Math.round(exportJob.progress * 100)}%
                  </span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                  <div
                    className={cn(
                      "h-full rounded-full transition-[width]",
                      exportJob.status === "failed" ? "bg-danger-500" : "bg-accent-500",
                    )}
                    style={{
                      width: `${Math.max(0, Math.min(100, exportJob.progress * 100))}%`,
                    }}
                  />
                </div>
                {exportJob.status === "failed" && exportJob.message ? (
                  <p className="mt-1 truncate text-xs text-fg-muted">
                    {operatorMessage(exportJob.message)}
                  </p>
                ) : null}
              </CardBody>
            </Card>
          ) : null}

          {subjects.length === 0 && faceClusters.length === 0 ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <EmptyState
                  title="No subjects yet"
                  description="Run diarization on the episode to create subjects, then reload this page. Face clusters appear after face detection runs."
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

              {carryoverPreview && carryoverPreview.rows.length > 0 ? (
                <div className="mt-4">
                  <CarryoverPanel
                    preview={carryoverPreview}
                    people={people}
                    saving={savingAny}
                    error={carryoverError}
                    onConfirm={(selections) => void confirmCarryover(selections)}
                  />
                </div>
              ) : null}

              <div className="mt-4 grid gap-4 lg:grid-cols-4">
                <div className="min-w-0 space-y-4 lg:col-span-1">
                  {subjects.length > 0 ? (
                    <SubjectQueue
                      loading={coreLoading}
                      subjects={subjects}
                      selectedCluster={selectedFace ? null : selectedCluster}
                      onSelect={selectSubject}
                    />
                  ) : null}
                  <FaceClusterQueue
                    loading={coreLoading}
                    clusters={faceClusters}
                    selectedKey={selectedFaceKey}
                    onSelect={selectFaceCluster}
                    unavailable={faceUnavailable}
                    seedProposals={seedProposals}
                    autoAssigning={savingAny}
                    onAutoAssign={() => void runFaceAutoAssign()}
                    onEnrolSeed={(personId, clusterKey) =>
                      void enrolSeedProposal(personId, clusterKey)
                    }
                  />
                  <SpeakerAuditSection episodeId={episode.id} refreshKey={attributionRefreshKey} />
                  <UnattributedTurnsSection
                    episodeId={episode.id}
                    refreshKey={attributionRefreshKey}
                  />
                </div>
                <div className="min-w-0 lg:col-span-3">
                  {selectedFace ? (
                    <FaceClusterSheet
                      key={`${selectedFace.key}:${[...selectedFace.track_ids].sort().join(",")}`}
                      cluster={selectedFace}
                      clusters={faceClusters}
                      suggestions={faceOverview?.suggestions ?? []}
                      conflicts={faceOverview?.conflicts ?? []}
                      people={people}
                      tracks={tracks}
                      sources={episode.sources}
                      excludedTrackIds={faceOverview?.excluded_track_ids ?? []}
                      episodeId={episode.id}
                      saving={savingAny}
                      error={selectedFaceError}
                      onStampAssignment={(personId) => void stampFaceAssignment(personId)}
                      onWithdrawAssignment={() => void withdrawFaceAssignment()}
                      onEnrolExemplar={(personId) => void enrolFaceExemplar(personId)}
                      onExcludeTrack={(trackId, excluded) =>
                        void excludeFaceTrack(trackId, excluded)
                      }
                      onMergeSuggestion={(intoKey) => mergeFaceSuggestion(intoKey)}
                      onGroupingChanged={(newKey, message) =>
                        handleFaceGroupingChanged(newKey, message)
                      }
                    />
                  ) : selected ? (
                    <SubjectSheet
                      subject={{ ...selected, personName: selectedPersonName }}
                      draft={selectedDraft}
                      dirty={selectedDirty}
                      people={people}
                      showId={episode.show_id}
                      tracks={tracks}
                      faceClusters={faceClusters}
                      faceReady={selectedFaceReady}
                      sources={episode.sources}
                      episodeId={episode.id}
                      episodeDurationS={episode.duration_s ?? 0}
                      voiceprints={selectedVoiceprints}
                      voiceOnFile={voiceOnFile}
                      canEnroll={canEnroll}
                      suggestions={suggestions}
                      suggestionsUnavailable={suggestionsUnavailable}
                      suggestionsDismissed={dismissedClusters.has(selected.cluster)}
                      saving={savingAny}
                      stampError={selectedError}
                      onPersonChange={(personId) => updateDraft(selected.cluster, { personId })}
                      onPeopleChange={() =>
                        void queryClient.invalidateQueries({
                          queryKey: QUERY_KEYS.people.list(episode.show_id),
                        })
                      }
                      onDismissSuggestions={() =>
                        setDismissedClusters((current) => new Set(current).add(selected.cluster))
                      }
                      onOpenMerge={() => setMergeOpen(true)}
                      onOpenSplit={() => setSplitOpen(true)}
                      onStamp={() => void stamp()}
                      onWithdraw={() => void withdraw()}
                      onVoiceprintsChange={handleVoiceprintsChange}
                    />
                  ) : (
                    <Card variant="bordered" padding="none">
                      <CardBody>
                        <p className="text-sm text-fg-muted">
                          Select a subject or a face cluster from the queue to review it. On a
                          narrow screen, use the queue strip above this panel.
                        </p>
                      </CardBody>
                    </Card>
                  )}
                </div>
              </div>

              {selected && !selectedFace ? (
                <MergeDialog
                  open={mergeOpen}
                  episodeId={id}
                  subjects={subjects}
                  currentCluster={selected.cluster}
                  onOpenChange={setMergeOpen}
                  onMerged={(intoCluster) => void handleMerged(intoCluster)}
                />
              ) : null}
              {selected && !selectedFace ? (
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
