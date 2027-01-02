import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import {
  api,
  type CarryoverConfirmInput,
  type CarryoverSelectionInput,
  type FaceClusterAssignInput,
  type MatchUpsertInput,
} from "../../api/client";
import { errorText } from "../../api/errors";
import { QUERY_KEYS } from "../../api/query-keys";
import type { FaceCluster, Job, Voiceprint } from "../../api/types";
import {
  draftPersonHasFace,
  faceClusterLabel,
  isDraftDirty,
  micSourceFor,
  subjectMicLabel,
} from "../review/review";
import type { Subject } from "../review/types";
import { EMPTY_DRAFT, type MappingCaseFile } from "./useMappingCaseFile";

export interface MappingReviewOptions {
  id: string;
  caseFile: MappingCaseFile;
  jobs: Job[];
  refreshJobs: () => Promise<void>;
}

/**
 * MappingPage's page-local review session: the write slots (stamp, face,
 * carry-over, export), their mutations and handlers, announcements, and the
 * selection-derived view the sheet renders. The case-file read/reconciliation
 * state stays in useMappingCaseFile; the page composes both and owns JSX.
 */
export function useMappingReview({ id, caseFile, jobs, refreshJobs }: MappingReviewOptions) {
  const queryClient = useQueryClient();
  const {
    episode,
    people,
    subjects,
    drafts,
    selectedCluster,
    selectedFaceKey,
    faceClusters,
    carryoverPreview,
    load,
    setSelectedCluster,
    setSelectedFaceKey,
  } = caseFile;

  const [savingFace, setSavingFace] = useState(false);
  // Carry-over confirm failures are page-local; the preview read itself is a query.
  const [carryoverError, setCarryoverError] = useState<string | null>(null);
  const [savingCarryover, setSavingCarryover] = useState(false);
  const [faceError, setFaceError] = useState<{ key: string; message: string } | null>(null);
  const [savingCluster, setSavingCluster] = useState<string | null>(null);
  const [stampError, setStampError] = useState<{ cluster: string; message: string } | null>(null);
  const [mergeOpen, setMergeOpen] = useState(false);
  const [splitOpen, setSplitOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  // One polite live region announces write outcomes; the inline messages stay
  // visual so a screen reader hears each outcome exactly once. The nonce makes
  // every announcement a fresh render even when the message repeats, so an
  // identical consecutive failure is announced again instead of bailing out.
  const [announcement, setAnnouncement] = useState<{ message: string; nonce: number } | null>(null);
  const announce = (message: string) => {
    setAnnouncement((current) => ({ message, nonce: (current?.nonce ?? 0) + 1 }));
  };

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

  const runExport = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await exportMut.mutateAsync();
      await refreshJobs();
      announce("Label export started.");
    } catch (err) {
      const message = errorText(err, "Could not start the export.");
      setExportError(message);
      announce(`Export failed: ${message}`);
    } finally {
      setExporting(false);
    }
  };

  // Selecting one kind of file replaces the other kind's sheet.
  const selectFaceCluster = (key: string) => {
    setFaceError(null);
    setSelectedFaceKey(key);
  };

  const handleVoiceprintsChange = (personId: string, prints: Voiceprint[]) => {
    queryClient.setQueryData<Voiceprint[]>(QUERY_KEYS.people.voiceprints(personId), prints);
  };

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
    let mutationDone = false;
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
      mutationDone = true;
      await load({ after: cluster, preserveDrafts: true, quiet: true });
      announce(`${name} stamped.`);
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not stamp the identity.",
      );
      setStampError({ cluster, message });
      announce(
        mutationDone
          ? `${name} stamped, but refresh failed: ${message}`
          : `Stamp failed for ${name}: ${message}`,
      );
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
    let mutationDone = false;
    try {
      await upsertMatchMut.mutateAsync({
        cluster,
        person_id: selected.personId,
        face_track_id: selected.faceTrackId,
        confirmed: false,
      });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true });
      announce(`Stamp withdrawn for ${name}.`);
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not withdraw the stamp.",
      );
      setStampError({ cluster, message });
      announce(
        mutationDone
          ? `Stamp withdrawn for ${name}, but refresh failed: ${message}`
          : `Withdraw failed for ${name}: ${message}`,
      );
    } finally {
      setSavingCluster(null);
    }
  };

  const confirmCarryover = async (selections: CarryoverSelectionInput[]) => {
    if (savingCarryover || savingCluster || savingFace || selections.length === 0) return;
    setSavingCarryover(true);
    setCarryoverError(null);
    let mutationDone = false;
    try {
      const result = await confirmCarryoverMut.mutateAsync({ attested: true, selections });
      mutationDone = true;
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
      const message = errorText(
        err,
        mutationDone
          ? "Could not refresh the case file."
          : "Could not confirm the carried-over mappings.",
      );
      setCarryoverError(message);
      announce(
        mutationDone
          ? `Carry-over saved, but refresh failed: ${message}`
          : `Carry-over failed: ${message}`,
      );
    } finally {
      setSavingCarryover(false);
    }
  };

  const handleMerged = async (intoCluster: string) => {
    setMergeOpen(false);
    try {
      await load({ preserveDrafts: true, quiet: true });
      setSelectedFaceKey(null);
      setSelectedCluster(intoCluster);
    } catch (err) {
      announce(`Merge refresh failed: ${errorText(err, "Could not refresh the case file.")}`);
    }
  };

  const handleSplit = async (newCluster: string) => {
    setSplitOpen(false);
    try {
      const nextSubjects = await load({ preserveDrafts: true, quiet: true });
      setSelectedFaceKey(null);
      setSelectedCluster(newCluster);
      const newSubject = nextSubjects?.find((subject) => subject.cluster === newCluster);
      announce(newSubject ? `Subject split into ${newSubject.code}.` : "Subject split.");
    } catch (err) {
      announce(`Split refresh failed: ${errorText(err, "Could not refresh the case file.")}`);
    }
  };

  // --- Face-cluster writes (person assignment attaches separately) ---

  // Grouping dialogs already performed their write; the reload below runs
  // under the page save slot so no sheet action can race the renumbered keys.
  const handleFaceGroupingChanged = async (newKey: string | null, message: string) => {
    setSavingFace(true);
    try {
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: newKey });
      announce(message);
    } catch (err) {
      announce(`Refresh failed: ${errorText(err, "Could not refresh the case file.")}`);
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
    let mutationDone = false;
    try {
      const result = await mergeFaceMut.mutateAsync({ fromKey, intoKey });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: result.key });
      announce(`Face clusters merged into ${faceClusterLabel(result.key)}.`);
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not merge the face clusters.",
      );
      setFaceError({ key: fromKey, message });
      announce(
        mutationDone
          ? `Face clusters merged, but refresh failed: ${message}`
          : `Face cluster merge failed for ${faceClusterLabel(fromKey)}: ${message}`,
      );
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
    let mutationDone = false;
    try {
      const result = await assignFaceMut.mutateAsync({
        clusterKey: key,
        input: { person_id: personId, confirmed: true },
      });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: result.key });
      announce(`Face cluster ${label} stamped to ${personName}.`);
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not stamp the face assignment.",
      );
      setFaceError({ key, message });
      announce(
        mutationDone
          ? `Face assignment saved for ${label}, but refresh failed: ${message}`
          : `Face assignment failed for ${label}: ${message}`,
      );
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
    let mutationDone = false;
    try {
      const result = await assignFaceMut.mutateAsync({
        clusterKey: key,
        input: { person_id: null, confirmed: false },
      });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: result.key });
      announce(`Face assignment withdrawn for ${label}.`);
    } catch (err) {
      const message = errorText(
        err,
        mutationDone
          ? "Could not refresh the case file."
          : "Could not withdraw the face assignment.",
      );
      setFaceError({ key, message });
      announce(
        mutationDone
          ? `Face assignment withdrawn for ${label}, but refresh failed: ${message}`
          : `Face assignment withdraw failed for ${label}: ${message}`,
      );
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
    let mutationDone = false;
    try {
      const result = await enrolFaceMut.mutateAsync({ clusterKey: key, personId });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: result.cluster.key });
      announce(
        result.faceprint_created
          ? "Enrolled " + label + " as exemplar for " + personName + "."
          : "Enrolled " + label + " as exemplar for " + personName + " (existing faceprint kept).",
      );
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not enrol the exemplar.",
      );
      setFaceError({ key, message });
      announce(
        mutationDone
          ? `Exemplar enrolled for ${label}, but refresh failed: ${message}`
          : `Exemplar enrolment failed for ${label}: ${message}`,
      );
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
    let mutationDone = false;
    try {
      const result = await enrolFaceMut.mutateAsync({ clusterKey, personId });
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: result.cluster.key });
      announce("Enrolled " + label + " as exemplar for " + personName + ".");
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not enrol the exemplar.",
      );
      setFaceError({ key: clusterKey, message });
      announce(
        mutationDone
          ? `Exemplar enrolled for ${label}, but refresh failed: ${message}`
          : `Exemplar enrolment failed for ${label}: ${message}`,
      );
    } finally {
      setSavingFace(false);
    }
  };

  const runFaceAutoAssign = async () => {
    if (savingFace || savingCluster) return;
    setSavingFace(true);
    setFaceError(null);
    let mutationDone = false;
    try {
      const fit = await fitFaceMut.mutateAsync();
      if (!fit.enabled) {
        mutationDone = true;
        await load({ preserveDrafts: true, quiet: true, faceKeyAfter: selectedFaceKey });
        announce("Auto-assign is disabled on the face model; fit updated, nothing assigned.");
        return;
      }
      const run = await runFaceMut.mutateAsync();
      mutationDone = true;
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: selectedFaceKey });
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
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Auto-assign failed.",
      );
      announce(
        mutationDone
          ? `Auto-assign completed, but refresh failed: ${message}`
          : `Auto-assign failed: ${message}`,
      );
    } finally {
      setSavingFace(false);
    }
  };

  const excludeFaceTrack = async (trackId: string, excluded: boolean) => {
    if (savingFace || savingCluster) return;
    const current = selectedFace;
    setSavingFace(true);
    setFaceError(null);
    let mutationDone = false;
    try {
      const overview = await excludeTrackMut.mutateAsync({ trackId, excluded });
      mutationDone = true;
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
      await load({ preserveDrafts: true, quiet: true, faceKeyAfter: nextKey });
      announce(excluded ? "Face track excluded." : "Face track re-included.");
    } catch (err) {
      const message = errorText(
        err,
        mutationDone ? "Could not refresh the case file." : "Could not update the face track.",
      );
      if (current) setFaceError({ key: current.key, message });
      announce(
        mutationDone
          ? `Face track updated, but refresh failed: ${message}`
          : `Face track update failed: ${message}`,
      );
    } finally {
      setSavingFace(false);
    }
  };

  return {
    announcement,
    exporting,
    exportError,
    exportJob,
    carryoverError,
    savingCarryover,
    mergeOpen,
    setMergeOpen,
    splitOpen,
    setSplitOpen,
    savingCluster,
    savingAny,
    selected,
    selectedPersonName,
    selectedDraft,
    selectedDirty,
    selectedVoiceprints,
    voiceOnFile,
    canEnroll,
    selectedError,
    selectedFaceReady,
    selectedFace,
    selectedFaceError,
    runExport,
    selectFaceCluster,
    handleVoiceprintsChange,
    stamp,
    withdraw,
    confirmCarryover,
    handleMerged,
    handleSplit,
    handleFaceGroupingChanged,
    mergeFaceSuggestion,
    stampFaceAssignment,
    withdrawFaceAssignment,
    enrolFaceExemplar,
    enrolSeedProposal,
    runFaceAutoAssign,
    excludeFaceTrack,
  };
}

/** Display name for a subject: person, then mic label, then code. */
export function subjectName(subject: Subject): string {
  return subject.personName ?? subjectMicLabel(subject) ?? subject.code;
}
