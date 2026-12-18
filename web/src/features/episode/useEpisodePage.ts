import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type RefObject, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { type AnalysisJobKind, api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type { EpisodeDetail, FaceTrack, Job, Season, Source, SpeakerTurn } from "../../api/types";
import { useEpisodeJobs } from "../timeline/useEpisodeJobs";

/**
 * Everything EpisodePage orchestrates: episode/tracks/turns/seasons queries,
 * the jobs hook, media and selection state, header actions, dialogs and the
 * derived flags the page renders. The page keeps only presentation.
 */
export interface EpisodePageModel {
  // data
  episode: EpisodeDetail | null;
  loading: boolean;
  error: unknown;
  load: () => Promise<void>;
  seasons: Season[];
  tracks: FaceTrack[];
  turns: SpeakerTurn[];
  analysisLoading: boolean;
  analysisError: unknown;
  // jobs
  jobs: Job[];
  updating: boolean;
  enqueue: (kind: AnalysisJobKind) => Promise<unknown>;
  analyzeSucceeded: boolean;
  exportRunning: boolean;
  canReingest: boolean;
  // media / selection
  selectedId: string;
  selected: Source | null;
  selectSource: (sourceId: string) => void;
  duration: number;
  currentTime: number;
  mediaRef: RefObject<HTMLMediaElement | null>;
  seek: (seconds: number) => void;
  onLoadedMetadata: (seconds: number) => void;
  onTimeUpdate: (seconds: number) => void;
  // header actions
  exporting: boolean;
  exportError: string | null;
  exportLabels: () => Promise<void>;
  buildingProject: boolean;
  buildNote: string | null;
  buildError: string | null;
  buildProject: () => Promise<void>;
  // re-ingest dialog
  reingestOpen: boolean;
  setReingestOpen: (open: boolean) => void;
  saving: boolean;
  formError: string | null;
  reingest: () => Promise<void>;
  // delete dialog
  deleteOpen: boolean;
  deleting: boolean;
  deleteError: string | null;
  openDelete: () => void;
  closeDelete: (nextOpen: boolean) => void;
  confirmDelete: () => Promise<void>;
  // season assignment
  movingSeason: boolean;
  seasonError: string | null;
  moveSeason: (value: string) => Promise<void>;
  // source reclassification
  sourceKindBusyId: string | null;
  sourceKindError: string | null;
  reclassifySource: (source: Source, kind: "mic" | "mixed") => Promise<void>;
}

/** Own EpisodePage's orchestration so the page is composition + JSX. */
export function useEpisodePage(id: string): EpisodePageModel {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  // TanStack keys the episode id, so navigating A->B cannot let a slow A
  // overwrite B: each id has its own cache entry and the query signal
  // cancels the superseded fetch.
  const episodeQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.detail(id),
    queryFn: ({ signal }) => api.getEpisode(id, signal),
    enabled: Boolean(id),
  });
  const episode: EpisodeDetail | null = episodeQuery.data ?? null;
  const [selectedId, setSelectedId] = useState("");
  const tracksQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.tracks(id),
    queryFn: ({ signal }) => api.listAllTracks(id, 500, signal),
    enabled: Boolean(id),
  });
  const turnsQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.turns(id),
    queryFn: ({ signal }) => api.listAllTurns(id, 500, signal),
    enabled: Boolean(id),
  });
  const tracks = tracksQuery.data ?? [];
  const turns = turnsQuery.data ?? [];
  const analysisError = tracksQuery.error ?? turnsQuery.error;
  const analysisLoading = tracksQuery.isPending || turnsQuery.isPending;
  const loading = episodeQuery.isPending;
  const error = episodeQuery.error;
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const mediaRef = useRef<HTMLMediaElement | null>(null);
  const { jobs, enqueue, refresh: refreshJobs, updating } = useEpisodeJobs(id);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [buildingProject, setBuildingProject] = useState(false);
  const [buildNote, setBuildNote] = useState<string | null>(null);
  const [buildError, setBuildError] = useState<string | null>(null);

  const [reingestOpen, setReingestOpenState] = useState(false);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const seasonsQuery = useQuery({
    queryKey: QUERY_KEYS.shows.seasons(episode?.show_id ?? ""),
    queryFn: ({ signal }) => api.listSeasons(episode?.show_id as string, signal),
    enabled: Boolean(episode?.show_id),
    retry: false,
  });
  const seasons: Season[] = seasonsQuery.data ?? [];
  const [movingSeason, setMovingSeason] = useState(false);
  const [seasonError, setSeasonError] = useState<string | null>(null);
  const [sourceKindBusyId, setSourceKindBusyId] = useState<string | null>(null);
  const [sourceKindError, setSourceKindError] = useState<string | null>(null);

  const load = async () => {
    await episodeQuery.refetch();
  };
  useEffect(() => {
    if (!episode) return;
    setDuration(episode.duration_s ?? 0);
    setSelectedId((current) => {
      if (episode.sources.some((source) => source.id === current)) return current;
      return (
        (episode.sources.find((source) => source.kind === "angle") ?? episode.sources[0])?.id ?? ""
      );
    });
  }, [episode?.id]);

  const exportMut = useMutation({ mutationFn: () => api.exportEpisode(id) });
  const buildMut = useMutation({ mutationFn: () => api.buildEditProject(id) });
  const ingestMut = useMutation({ mutationFn: () => api.ingestEpisode(id) });
  const assignSeasonMut = useMutation({
    mutationFn: (seasonId: string | null) => api.assignSeason(id, seasonId),
  });
  const setSourceKindMut = useMutation({
    mutationFn: (vars: { sourceId: string; kind: "mic" | "mixed" }) =>
      api.setSourceKind(id, vars.sourceId, vars.kind),
  });
  const deleteMut = useMutation({ mutationFn: () => api.deleteEpisode(id) });

  const completedJobs = jobs
    .filter((job) => job.status === "succeeded")
    .map((job) => job.id)
    .join(",");
  const seenCompletedRef = useRef("");
  useEffect(() => {
    if (!completedJobs) return;
    if (seenCompletedRef.current === completedJobs) return;
    const first = seenCompletedRef.current === "";
    seenCompletedRef.current = completedJobs;
    if (first) return;
    void queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.tracks(id) });
    void queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.turns(id) });
    void queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.stats(id) });
  }, [completedJobs, id, queryClient]);

  useEffect(() => {
    setCurrentTime(0);
  }, [selectedId]);

  // Output-derived sub-step states for AnalysisPanel. Embed voices has no
  // truthful per-turn/per-cluster flag in the loaded data: SpeakerTurnOut
  // carries none, and MatchOverview.voiceprint is the show-scoped
  // enrolled-person flag, not this episode's embed output.
  // analyze_episode runs embed_voices unconditionally after diarization and
  // a failure aborts the job, so a succeeded analyze job plus existing
  // turns proves the step ran via Analyze episode (but not that
  // voiceprints.json is non-empty).
  const analyzeSucceeded = jobs.some(
    (job) => job.kind === "analyze_episode" && job.status === "succeeded",
  );

  // The jobs hook polls this episode only; a missing episode_id is tolerated
  // for jobs the API returns without one.
  const exportRunning = jobs.some(
    (job) =>
      job.kind === "export_labels" &&
      (job.status === "queued" || job.status === "running") &&
      (!job.episode_id || job.episode_id === id),
  );

  const exportLabels = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await exportMut.mutateAsync();
      await refreshJobs();
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Could not start the export.");
    } finally {
      setExporting(false);
    }
  };

  const buildProject = async () => {
    setBuildingProject(true);
    setBuildNote(null);
    setBuildError(null);
    try {
      await buildMut.mutateAsync();
      setBuildNote("Edit project build queued.");
      await refreshJobs();
    } catch (err) {
      setBuildError(err instanceof Error ? err.message : "Could not start the build.");
    } finally {
      setBuildingProject(false);
    }
  };

  const selected = episode?.sources.find((source) => source.id === selectedId) ?? null;
  const canReingest = episode?.status === "pending" || episode?.status === "failed";

  const selectSource = (sourceId: string) => {
    setSelectedId(sourceId);
  };

  const seek = (seconds: number) => {
    const media = mediaRef.current;
    if (media) {
      media.currentTime = Math.max(0, seconds);
    }
    setCurrentTime(Math.max(0, seconds));
  };

  const onLoadedMetadata = (seconds: number) => {
    setDuration((current) => (Number.isFinite(seconds) && seconds > 0 ? seconds : current));
  };

  const onTimeUpdate = (seconds: number) => {
    setCurrentTime(seconds);
  };

  const setReingestOpen = (open: boolean) => {
    setReingestOpenState(open);
    if (!open) {
      setFormError(null);
    }
  };

  const reingest = async () => {
    setSaving(true);
    setFormError(null);
    try {
      const updated = await ingestMut.mutateAsync();
      queryClient.setQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(id), updated);
      setSelectedId(updated.sources[0]?.id ?? "");
      setReingestOpen(false);
      try {
        await api.enqueueJob("analyze_episode", id);
      } catch {
        // Ingest is complete; analysis can be started from the panel.
      }
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Re-ingest failed.");
    } finally {
      setSaving(false);
    }
  };

  const openDelete = () => {
    setDeleteError(null);
    setDeleteOpen(true);
  };

  const closeDelete = (nextOpen: boolean) => {
    if (!nextOpen && !deleting) {
      setDeleteOpen(false);
      setDeleteError(null);
    }
  };

  const moveSeason = async (value: string) => {
    if (!episode) return;
    const seasonId = value || null;
    if ((episode.season_id ?? null) === seasonId) return;
    setMovingSeason(true);
    setSeasonError(null);
    try {
      const updated = await assignSeasonMut.mutateAsync(seasonId);
      queryClient.setQueryData<EpisodeDetail>(QUERY_KEYS.episodes.detail(id), updated);
    } catch (err) {
      setSeasonError(err instanceof Error ? err.message : "Could not update the season.");
    } finally {
      setMovingSeason(false);
    }
  };

  const reclassifySource = async (source: Source, kind: "mic" | "mixed") => {
    if (!episode) return;
    setSourceKindBusyId(source.id);
    setSourceKindError(null);
    try {
      await setSourceKindMut.mutateAsync({ sourceId: source.id, kind });
      await load();
    } catch (err) {
      setSourceKindError(err instanceof Error ? err.message : "Could not update the source role.");
    } finally {
      setSourceKindBusyId(null);
    }
  };

  const confirmDelete = async () => {
    if (!episode) return;
    const showId = episode.show_id;
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteMut.mutateAsync();
      setDeleteOpen(false);
      void navigate(`/shows/${showId}`);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Could not delete the episode.");
    } finally {
      setDeleting(false);
    }
  };

  return {
    episode,
    loading,
    error,
    load,
    seasons,
    tracks,
    turns,
    analysisLoading,
    analysisError,
    jobs,
    updating,
    enqueue: (kind) => enqueue(kind),
    analyzeSucceeded,
    exportRunning,
    canReingest,
    selectedId,
    selected,
    selectSource,
    duration,
    currentTime,
    mediaRef,
    seek,
    onLoadedMetadata,
    onTimeUpdate,
    exporting,
    exportError,
    exportLabels,
    buildingProject,
    buildNote,
    buildError,
    buildProject,
    reingestOpen,
    setReingestOpen,
    saving,
    formError,
    reingest,
    deleteOpen,
    deleting,
    deleteError,
    openDelete,
    closeDelete,
    confirmDelete,
    movingSeason,
    seasonError,
    moveSeason,
    sourceKindBusyId,
    sourceKindError,
    reclassifySource,
  };
}
