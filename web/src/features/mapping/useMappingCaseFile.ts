import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type Dispatch, type SetStateAction, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type {
  CarryoverPreview,
  EpisodeDetail,
  FaceCluster,
  FaceClusters,
  FaceTrack,
  IdentitySuggestions,
  MatchOverview,
  Page,
  Person,
  SeedProposal,
  SpeakerTurn,
} from "../../api/types";
import {
  buildSubjects,
  micPrefillPersonId,
  nextSelectedCluster,
  resolveFaceSelection,
} from "../review/review";
import type { ReviewDraft, Subject } from "../review/types";

export interface LoadOptions {
  /** Rotate the selection to the next uncleared subject after this cluster. */
  after?: string;
  /** Keep dirty drafts for other clusters across a write-triggered reload. */
  preserveDrafts?: boolean;
  /** Reload in place instead of replacing the page with the loading state. */
  quiet?: boolean;
  /**
   * Land on this face cluster after a grouping write, by its fresh key.
   * `null` clears the face selection explicitly (distinct from omitting the
   * option, which re-derives the previous selection by track membership).
   */
  faceKeyAfter?: string | null;
}

export const EMPTY_DRAFT: ReviewDraft = { personId: "", faceTrackId: "" };

function draftFromRow(row: MatchOverview): ReviewDraft {
  return { personId: row.person_id ?? "", faceTrackId: row.face_track_id ?? "" };
}

export interface MappingCaseFile {
  // query-derived read data (exactly what the page consumes today)
  episode: EpisodeDetail | null;
  showName: string;
  rows: MatchOverview[];
  people: Person[];
  tracks: FaceTrack[];
  turns: SpeakerTurn[];
  subjects: Subject[];
  suggestions: IdentitySuggestions | null;
  suggestionsUnavailable: boolean;
  faceOverview: FaceClusters | null;
  faceUnavailable: boolean;
  faceClusters: FaceCluster[];
  seedProposals: SeedProposal[] | null;
  carryoverPreview: CarryoverPreview | null;
  coreLoading: boolean;
  coreError: unknown;
  // local case-file state
  drafts: Record<string, ReviewDraft>;
  dismissedClusters: Set<string>;
  selectedCluster: string | null;
  selectedFaceKey: string | null;
  attributionRefreshKey: number;
  // actions
  load: (options?: LoadOptions) => Promise<Subject[] | undefined>;
  updateDraft: (cluster: string, patch: Partial<ReviewDraft>) => void;
  selectSubject: (cluster: string) => void;
  selectFaceCluster: (key: string) => void;
  setDismissedClusters: Dispatch<SetStateAction<Set<string>>>;
  setSelectedCluster: Dispatch<SetStateAction<string | null>>;
  setSelectedFaceKey: Dispatch<SetStateAction<string | null>>;
}

/**
 * The MappingPage case-file read/reconciliation state machine: case-file
 * queries, draft/selection reconciliation, the imperative reload protocol and
 * the orchestration effects. The page composes it and keeps only write
 * handlers, page-local error slots, announcements and JSX.
 */
export function useMappingCaseFile(id: string, completedJobs: string): MappingCaseFile {
  const queryClient = useQueryClient();
  // Local state is only genuine UI state: drafts, selection, dismissals.
  const [drafts, setDrafts] = useState<Record<string, ReviewDraft>>({});
  // Dismissals live for the page session (not localStorage), keyed by cluster
  // and reset when the episode changes.
  const [dismissedClusters, setDismissedClusters] = useState<Set<string>>(new Set());
  const [selectedCluster, setSelectedCluster] = useState<string | null>(null);
  const [selectedFaceKey, setSelectedFaceKey] = useState<string | null>(null);
  // Mic prefills already offered this session, keyed by cluster: clearing a
  // prefill removes its entry so a reload does not resurrect it.
  const micPrefillsRef = useRef<Map<string, string>>(new Map());
  // Bumped by write-triggered (quiet) reloads so the self-fetching
  // audit/unattributed sections refetch attribution after a confirmation.
  const [attributionRefreshKey, setAttributionRefreshKey] = useState(0);

  // Case-file reads: every query result is rendered by the page. Subjects are
  // a pure derivation (useMemo over buildSubjects); only drafts/selection are
  // reconciled into local state when the core data signature changes.
  const episodeQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.detail(id),
    queryFn: ({ signal }) => api.getEpisode(id, signal),
    enabled: Boolean(id),
  });
  const showIdForReads = episodeQuery.data?.show_id ?? "";
  const showQuery = useQuery({
    queryKey: QUERY_KEYS.shows.detail(showIdForReads),
    queryFn: ({ signal }) => api.getShow(showIdForReads, signal),
    enabled: Boolean(showIdForReads),
  });
  const matchesQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.matches(id),
    queryFn: ({ signal }) => api.listMatches(id, signal),
    enabled: Boolean(id),
  });
  const peopleQuery = useQuery({
    queryKey: QUERY_KEYS.people.list(showIdForReads),
    queryFn: ({ signal }) => api.listPeople(showIdForReads, "", 500, signal),
    enabled: Boolean(showIdForReads),
  });
  const tracksQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.trackPage(id),
    queryFn: ({ signal }) => api.listTracks(id, 500, 0, signal),
    enabled: Boolean(id),
  });
  const turnsQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.turns(id),
    queryFn: ({ signal }) => api.listAllTurns(id, 500, signal),
    enabled: Boolean(id),
  });
  // Advisory reads settle into their own state: a failed suggestions/face/
  // seed/carryover read must not blank the case file or block stamping.
  const suggestionsQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.identitySuggestions(id),
    queryFn: ({ signal }) => api.getIdentitySuggestions(id, signal),
    enabled: Boolean(id),
    retry: false,
  });
  const faceClustersQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.faceClusters(id),
    queryFn: ({ signal }) => api.listFaceClusters(id, signal),
    enabled: Boolean(id),
    retry: false,
  });
  const seedQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.seedProposals(id),
    queryFn: ({ signal }) => api.getSeedProposals(id, signal),
    enabled: Boolean(id),
    retry: false,
  });
  const carryoverQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.carryoverPreview(id),
    queryFn: ({ signal }) => api.getCarryoverPreview(id, signal),
    enabled: Boolean(id),
    retry: false,
  });

  const episode = episodeQuery.data ?? null;
  const showName = showQuery.data?.name ?? "";
  const rows = matchesQuery.data ?? [];
  const people = peopleQuery.data?.items ?? [];
  const tracks = tracksQuery.data?.items ?? [];
  const turns = turnsQuery.data ?? [];
  const subjects = useMemo(
    () => (episode ? buildSubjects({ episode, matches: rows, tracks, turns }) : ([] as Subject[])),
    [episode, rows, tracks, turns],
  );
  const suggestions = suggestionsQuery.data ?? null;
  const suggestionsUnavailable = suggestionsQuery.isError;
  const faceOverview = faceClustersQuery.data ?? null;
  const faceUnavailable = faceClustersQuery.isError;
  const faceClusters = faceOverview?.clusters ?? [];
  const seedProposals = seedQuery.data?.proposals ?? null;
  const carryoverPreview = carryoverQuery.data ?? null;
  const coreLoading =
    episodeQuery.isPending ||
    matchesQuery.isPending ||
    tracksQuery.isPending ||
    turnsQuery.isPending ||
    (Boolean(showIdForReads) && (showQuery.isPending || peopleQuery.isPending));
  const coreError =
    episodeQuery.error ??
    showQuery.error ??
    matchesQuery.error ??
    peopleQuery.error ??
    tracksQuery.error ??
    turnsQuery.error;

  // --- Draft/selection reconciliation (pure transform over query data) ---
  // applyReconciliation derives the next drafts/selection from the query
  // cache. It runs exactly once per load, AFTER every refetched query
  // (including face clusters) has settled - never on the first partial
  // landing, which would consume preserveDrafts/after/quiet/faceKeyAfter
  // against stale data and lose them. The effect below covers the initial
  // mount (no load call): it also waits for the full signature to settle
  // and is suppressed while a load is in flight (load applies atomically).
  const pendingOptionsRef = useRef<LoadOptions>({});
  const prevCoreSigRef = useRef<string | null>(null);
  const prevRowsRef = useRef<MatchOverview[]>([]);
  const prevFaceTracksRef = useRef<Map<string, string[]>>(new Map());
  const loadInFlightRef = useRef(false);
  const loadTokenRef = useRef(0);
  const currentIdRef = useRef(id);
  currentIdRef.current = id;
  const advisorySettled =
    suggestionsQuery.isFetched &&
    faceClustersQuery.isFetched &&
    seedQuery.isFetched &&
    carryoverQuery.isFetched;
  const coreReady = Boolean(
    episodeQuery.data &&
      showQuery.data &&
      matchesQuery.data &&
      peopleQuery.data &&
      tracksQuery.data &&
      turnsQuery.data,
  );
  const coreSig =
    coreReady && advisorySettled
      ? [
          episodeQuery.dataUpdatedAt,
          matchesQuery.dataUpdatedAt,
          tracksQuery.dataUpdatedAt,
          turnsQuery.dataUpdatedAt,
          suggestionsQuery.dataUpdatedAt,
          faceClustersQuery.dataUpdatedAt,
          seedQuery.dataUpdatedAt,
          carryoverQuery.dataUpdatedAt,
          showQuery.dataUpdatedAt,
          peopleQuery.dataUpdatedAt,
        ].join(":")
      : null;

  const applyReconciliation = (options: LoadOptions): Subject[] | undefined => {
    const ep = queryClient.getQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(id));
    const loadedMatches =
      queryClient.getQueryData<MatchOverview[]>(QUERY_KEYS.episodes.matches(id)) ?? [];
    if (!ep) return undefined;
    const loadedPeople =
      queryClient.getQueryData<Page<Person>>(QUERY_KEYS.people.list(ep.show_id))?.items ?? [];
    const loadedTracks =
      queryClient.getQueryData<Page<FaceTrack>>(QUERY_KEYS.episodes.trackPage(id))?.items ?? [];
    const loadedTurns =
      queryClient.getQueryData<SpeakerTurn[]>(QUERY_KEYS.episodes.turns(id)) ?? [];
    const face = queryClient.getQueryData<FaceClusters>(QUERY_KEYS.episodes.faceClusters(id));
    const nextSubjects = buildSubjects({
      episode: ep,
      matches: loadedMatches,
      tracks: loadedTracks,
      turns: loadedTurns,
    });
    const rowByClusterLoaded = new Map(loadedMatches.map((row) => [row.cluster, row]));
    const nextDrafts: Record<string, ReviewDraft> = {};
    for (const subject of nextSubjects) {
      const row = rowByClusterLoaded.get(subject.cluster);
      const draft = row ? draftFromRow(row) : { ...EMPTY_DRAFT };
      // Dedicated-mic prefill: a draft-only suggestion from a unique
      // normalised name/alias/mic-title match, only while the filed match
      // has no person yet. Never auto-confirmed.
      if (!draft.personId && !row?.person_id) {
        let prefilled = micPrefillsRef.current.get(subject.cluster);
        if (!prefilled) {
          const found = micPrefillPersonId(subject.micKey, loadedPeople);
          if (found) {
            micPrefillsRef.current.set(subject.cluster, found);
            prefilled = found;
          }
        }
        if (prefilled) draft.personId = prefilled;
      }
      nextDrafts[subject.cluster] = draft;
    }
    setDrafts((currentDrafts) => {
      if (!options.preserveDrafts) return nextDrafts;
      // A stamp/withdraw/merge reload must not silently discard edits the
      // user has pending on other subjects, including clusters that have
      // turns but no match row yet (they are absent from nextDrafts).
      const preserved = { ...nextDrafts };
      const previousRows = new Map(prevRowsRef.current.map((row) => [row.cluster, row]));
      const liveClusters = new Set(nextSubjects.map((subject) => subject.cluster));
      for (const [cluster, draft] of Object.entries(currentDrafts)) {
        if (!liveClusters.has(cluster)) continue;
        const row = previousRows.get(cluster);
        const edited =
          draft.personId !== (row?.person_id ?? "") ||
          draft.faceTrackId !== (row?.face_track_id ?? "");
        if (edited) preserved[cluster] = draft;
      }
      return preserved;
    });
    setSelectedCluster((current) => nextSelectedCluster(nextSubjects, current, options.after));
    setSelectedFaceKey((current) =>
      resolveFaceSelection({
        explicitKey: options.faceKeyAfter,
        currentKey: current,
        previousTracksByKey: prevFaceTracksRef.current,
        freshClusters: face?.clusters ?? [],
      }),
    );
    if (options.quiet) setAttributionRefreshKey((key) => key + 1);
    prevRowsRef.current = loadedMatches;
    prevFaceTracksRef.current = new Map(
      (face?.clusters ?? []).map((cluster) => [cluster.key, cluster.track_ids] as const),
    );
    return nextSubjects;
  };

  // Initial-mount application (load() applies atomically itself and syncs
  // prevCoreSigRef, so this effect never re-applies a consumed load).
  useEffect(() => {
    if (coreSig === null || loadInFlightRef.current) return;
    if (prevCoreSigRef.current === coreSig) return;
    prevCoreSigRef.current = coreSig;
    const options = pendingOptionsRef.current;
    pendingOptionsRef.current = {};
    applyReconciliation(options);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [coreSig]);

  // Refresh the case file after a write (or on retry / job completion):
  // snapshot the previous face-cluster membership (keys are recomputed
  // server-side per read, so selection is re-derived from tracks, never
  // retained by key string alone), refetch every case-file query, and only
  // AFTER all of them have settled apply the reconciliation exactly once
  // with the caller's options - faceKeyAfter resolves against the fresh
  // face list, preserved drafts are compared against the pre-load rows.
  // Resolves to the subjects just loaded (undefined when there is no
  // episode), so write handlers can name a subject from fresh data instead
  // of a stale closure.
  const load = async (options: LoadOptions = {}): Promise<Subject[] | undefined> => {
    if (!id) return undefined;
    const requestedId = id;
    const token = ++loadTokenRef.current;
    loadInFlightRef.current = true;
    const cachedFace = queryClient.getQueryData<FaceClusters>(QUERY_KEYS.episodes.faceClusters(id));
    prevFaceTracksRef.current = new Map(
      (cachedFace?.clusters ?? []).map((cluster) => [cluster.key, cluster.track_ids] as const),
    );
    const showId =
      queryClient.getQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(id))?.show_id ??
      showIdForReads;
    const keys: Array<readonly unknown[]> = [
      QUERY_KEYS.episodes.detail(id),
      QUERY_KEYS.episodes.matches(id),
      QUERY_KEYS.episodes.trackPage(id),
      QUERY_KEYS.episodes.turns(id),
      QUERY_KEYS.episodes.identitySuggestions(id),
      QUERY_KEYS.episodes.faceClusters(id),
      QUERY_KEYS.episodes.seedProposals(id),
      QUERY_KEYS.episodes.carryoverPreview(id),
    ];
    if (showId) {
      keys.push(QUERY_KEYS.shows.detail(showId), QUERY_KEYS.people.list(showId));
    }
    const requiredKeys: Array<readonly unknown[]> = [
      QUERY_KEYS.episodes.detail(id),
      QUERY_KEYS.episodes.matches(id),
      QUERY_KEYS.episodes.trackPage(id),
      QUERY_KEYS.episodes.turns(id),
      QUERY_KEYS.episodes.faceClusters(id),
    ];
    if (showId) {
      requiredKeys.push(QUERY_KEYS.shows.detail(showId), QUERY_KEYS.people.list(showId));
    }
    try {
      await Promise.all(
        keys.map((queryKey) => queryClient.refetchQueries({ queryKey, exact: true })),
      );
      // Navigating A->B while this load was in flight: the newer episode's
      // queries own the page now; applying would resurrect A's reconciliation.
      if (currentIdRef.current !== requestedId || loadTokenRef.current !== token) return undefined;
      // Record the post-refetch signature before any failure handling so the
      // mount effect does not reconcile a mixed stale/fresh state when a
      // required refetch fails after others updated dataUpdatedAt.
      prevCoreSigRef.current = keys
        .map((queryKey) => queryClient.getQueryState(queryKey)?.dataUpdatedAt ?? 0)
        .join(":");
      for (const queryKey of requiredKeys) {
        const state = queryClient.getQueryState(queryKey);
        if (state?.status === "error") {
          throw state.error ?? new Error("Case file refresh failed.");
        }
      }
    } finally {
      if (loadTokenRef.current === token) loadInFlightRef.current = false;
    }
    if (currentIdRef.current !== requestedId || loadTokenRef.current !== token) return undefined;
    const applied = applyReconciliation(options);
    return applied;
  };

  useEffect(() => {
    // A new episode is a new review session: dismissals never leak across it,
    // the next core-data arrival re-derives drafts/selection from scratch,
    // and completed-jobs priming restarts (null = not yet observed, distinct
    // from an observed empty completed set).
    setDismissedClusters(new Set());
    micPrefillsRef.current = new Map();
    setSelectedFaceKey(null);
    pendingOptionsRef.current = {};
    prevCoreSigRef.current = null;
    prevRowsRef.current = [];
    prevFaceTracksRef.current = new Map();
    prevCompletedRef.current = null;
  }, [id]);

  const prevCompletedRef = useRef<string | null>(null);
  useEffect(() => {
    // Reload the case file when an analysis job finishes while this page is
    // open. The null sentinel primes on first observation only, so mount
    // does not double-fetch reads the queries are already performing - but
    // an observed "" (nothing succeeded yet) is a real observation: the
    // first job to succeed afterwards is a change and must reload.
    if (prevCompletedRef.current === null) {
      prevCompletedRef.current = completedJobs;
      return;
    }
    if (prevCompletedRef.current !== completedJobs) {
      prevCompletedRef.current = completedJobs;
      if (completedJobs) {
        void load().catch(() => {
          // Required refetch failure is surfaced through query error state; avoid
          // an unhandled rejection from this background refresh.
        });
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [completedJobs]);

  /** Merge a patch into one subject's unsaved draft. */
  const updateDraft = (cluster: string, patch: Partial<ReviewDraft>) => {
    if (patch.personId !== undefined && patch.personId.trim() === "") {
      // Clearing the picker withdraws any mic prefill for this cluster.
      micPrefillsRef.current.delete(cluster);
    }
    setDrafts((current) => ({
      ...current,
      [cluster]: { ...(current[cluster] ?? EMPTY_DRAFT), ...patch },
    }));
  };

  // Selecting one kind of file replaces the other kind's sheet.
  const selectSubject = (cluster: string) => {
    setSelectedFaceKey(null);
    setSelectedCluster(cluster);
  };

  const selectFaceCluster = (key: string) => {
    setSelectedFaceKey(key);
  };

  return {
    episode,
    showName,
    rows,
    people,
    tracks,
    turns,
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
    selectFaceCluster,
    setDismissedClusters,
    setSelectedCluster,
    setSelectedFaceKey,
  };
}
