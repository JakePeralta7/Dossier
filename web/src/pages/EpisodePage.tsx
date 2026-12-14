import {
  type BadgeVariant,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  ConfirmDialog,
  cn,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Loading,
  PageLayout,
  Select,
  StatusBadge,
} from "@ui";
import { Clapperboard, Download, Film, Hammer, Scissors, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import {
  formatDuration,
  isSynthesizedMix,
  isVideoSource,
  sourceDetail,
  sourceKindLabel,
} from "../api/format";
import type { EpisodeDetail, FaceTrack, Season, Source, SpeakerTurn } from "../api/types";
import { EpisodeStatsPanel } from "../features/stats/StatsPanel";
import { AnalysisPanel } from "../features/timeline/AnalysisPanel";
import { FaceGallery } from "../features/timeline/FaceGallery";
import { Timeline } from "../features/timeline/Timeline";
import { TranscriptPanel } from "../features/timeline/TranscriptPanel";
import { useEpisodeJobs } from "../features/timeline/useEpisodeJobs";

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: "neutral",
  ingesting: "warning",
  ready: "success",
  failed: "danger",
};

export function EpisodePage() {
  const { id = "" } = useParams<{ id: string }>();
  const navigate = useNavigate();
  // Latest episode id, for stale-response guards in load/loadAnalysis: a
  // continuation whose captured id no longer matches must not touch state,
  // or navigating A→B with a slow A would let A overwrite B (and A's
  // `finally` clear B's loading state).
  const currentIdRef = useRef(id);
  currentIdRef.current = id;
  const [episode, setEpisode] = useState<EpisodeDetail | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [tracks, setTracks] = useState<FaceTrack[]>([]);
  const [turns, setTurns] = useState<SpeakerTurn[]>([]);
  const [analysisError, setAnalysisError] = useState<unknown>(null);
  const [analysisLoading, setAnalysisLoading] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const mediaRef = useRef<HTMLMediaElement | null>(null);
  const { jobs, enqueue, refresh: refreshJobs } = useEpisodeJobs(id);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [buildingProject, setBuildingProject] = useState(false);
  const [buildNote, setBuildNote] = useState<string | null>(null);
  const [buildError, setBuildError] = useState<string | null>(null);

  const [open, setOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [seasons, setSeasons] = useState<Season[]>([]);
  const [movingSeason, setMovingSeason] = useState(false);
  const [seasonError, setSeasonError] = useState<string | null>(null);
  const [sourceKindBusyId, setSourceKindBusyId] = useState<string | null>(null);
  const [sourceKindError, setSourceKindError] = useState<string | null>(null);

  const load = async () => {
    if (!id) return;
    const requestedId = id;
    const isCurrent = () => currentIdRef.current === requestedId;
    setLoading(true);
    setError(null);
    try {
      const detail = await api.getEpisode(requestedId);
      if (!isCurrent()) return;
      setEpisode(detail);
      setDuration(detail.duration_s ?? 0);
      setSelectedId((current) => {
        if (detail.sources.some((source) => source.id === current)) return current;
        return (
          (detail.sources.find((source) => source.kind === "angle") ?? detail.sources[0])?.id ?? ""
        );
      });
    } catch (err) {
      if (isCurrent()) setError(err);
    } finally {
      if (isCurrent()) setLoading(false);
    }
  };

  const loadAnalysis = async () => {
    if (!id) return;
    const requestedId = id;
    const isCurrent = () => currentIdRef.current === requestedId;
    setAnalysisLoading(true);
    try {
      const [allTracks, allTurns] = await Promise.all([
        api.listAllTracks(requestedId),
        api.listAllTurns(requestedId),
      ]);
      if (!isCurrent()) return;
      setTracks(allTracks);
      setTurns(allTurns);
      setAnalysisError(null);
    } catch (err) {
      if (isCurrent()) setAnalysisError(err);
    } finally {
      if (isCurrent()) setAnalysisLoading(false);
    }
  };

  useEffect(() => {
    void load();
    void loadAnalysis();
  }, [id]);

  useEffect(() => {
    const showId = episode?.show_id;
    if (!showId) return;
    let alive = true;
    api
      .listSeasons(showId)
      .then((list) => {
        if (alive) setSeasons(list);
      })
      .catch(() => {
        if (alive) setSeasons([]);
      });
    return () => {
      alive = false;
    };
  }, [episode?.show_id]);

  const completedJobs = jobs
    .filter((job) => job.status === "succeeded")
    .map((job) => job.id)
    .join(",");
  useEffect(() => {
    if (completedJobs) void loadAnalysis();
  }, [completedJobs]);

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
      await api.exportEpisode(id);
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
      await api.buildEditProject(id);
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

  const seek = (seconds: number) => {
    const media = mediaRef.current;
    if (media) {
      media.currentTime = Math.max(0, seconds);
    }
    setCurrentTime(Math.max(0, seconds));
  };

  const reingest = async () => {
    setSaving(true);
    setFormError(null);
    try {
      const updated = await api.ingestEpisode(id);
      setEpisode(updated);
      setSelectedId(updated.sources[0]?.id ?? "");
      setOpen(false);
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
      const updated = await api.assignSeason(episode.id, seasonId);
      setEpisode(updated);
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
      await api.setSourceKind(episode.id, source.id, kind);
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
      await api.deleteEpisode(id);
      setDeleteOpen(false);
      void navigate(`/shows/${showId}`);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Could not delete the episode.");
    } finally {
      setDeleting(false);
    }
  };

  return (
    <PageLayout
      title={episode?.title || "Episode"}
      subtitle={
        episode ? (
          <span className="inline-flex items-center gap-2">
            <StatusBadge status={episode.status} toneMap={EPISODE_TONES} />
            <span>{formatDuration(episode.duration_s)}</span>
            <span>·</span>
            <span>
              {episode.sources.length} source{episode.sources.length === 1 ? "" : "s"}
            </span>
          </span>
        ) : (
          "Episode"
        )
      }
      maxWidth="xl"
      icon={<Film className="text-fg-muted" size={22} />}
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
            { label: episode?.title || "Episode" },
          ]}
        />
      }
      actions={
        <div className="flex flex-col items-end gap-1">
          <div className="flex flex-wrap items-center gap-2">
            {canReingest ? (
              <Button variant="secondary" onClick={() => setOpen(true)}>
                Re-ingest
              </Button>
            ) : null}
            <Button asChild variant="secondary">
              <Link to={`/episodes/${id}/editor`}>
                <Clapperboard size={15} /> Open in editor
              </Link>
            </Button>
            <Button
              variant="secondary"
              loading={buildingProject}
              disabled={buildingProject || !episode}
              onClick={() => void buildProject()}
            >
              <Hammer size={15} /> Build edit project
            </Button>
            <Button
              variant="secondary"
              loading={exporting}
              disabled={exportRunning}
              onClick={() => void exportLabels()}
            >
              <Download size={16} /> Export labels
            </Button>
            <Button variant="danger-outline" disabled={!episode || deleting} onClick={openDelete}>
              <Trash2 size={16} /> Delete episode
            </Button>
            <Link
              className="text-sm text-accent-600 hover:underline"
              to={`/episodes/${id}/mapping`}
            >
              <Scissors className="mr-1 inline" size={15} /> Identity review
            </Link>
          </div>
          {exportError ? (
            <p role="alert" className="text-sm text-danger-700">
              {exportError}
            </p>
          ) : null}
          {buildError ? (
            <p role="alert" className="text-sm text-danger-700">
              {buildError}
            </p>
          ) : buildNote ? (
            <p role="status" className="text-sm text-fg-muted">
              {buildNote}
            </p>
          ) : null}
        </div>
      }
    >
      {loading ? (
        <Loading label="Loading episode…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : episode ? (
        <>
          <div className="mb-4 max-w-sm space-y-2">
            <Field label="Season">
              <Select
                value={episode.season_id ?? ""}
                disabled={movingSeason}
                onChange={(event) => void moveSeason(event.target.value)}
              >
                <option value="">No season</option>
                {episode.season_id && !seasons.some((season) => season.id === episode.season_id) ? (
                  <option value={episode.season_id}>{episode.season_name ?? "Season"}</option>
                ) : null}
                {seasons.map((season) => (
                  <option key={season.id} value={season.id}>
                    {season.name}
                  </option>
                ))}
              </Select>
            </Field>
            {seasonError ? (
              <p role="alert" className="text-sm text-danger-700">
                {seasonError}
              </p>
            ) : null}
          </div>

          <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <Card variant="bordered" padding="none">
              <CardHeader title="Playback" />
              <CardBody>
                {selected ? (
                  <div className="space-y-3">
                    {isVideoSource(selected) ? (
                      <video
                        key={selected.id}
                        ref={(node) => {
                          mediaRef.current = node;
                        }}
                        className="aspect-video w-full rounded-lg bg-overlay-scrim"
                        controls
                        preload="metadata"
                        src={api.mediaUrl(episode.id, selected.id)}
                        onLoadedMetadata={(event) => {
                          const value = event.currentTarget.duration;
                          setDuration(
                            Number.isFinite(value) && value > 0 ? value : (episode.duration_s ?? 0),
                          );
                        }}
                        onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
                      />
                    ) : (
                      <div className="rounded-lg border border-border bg-bg-inset p-6">
                        <audio
                          key={selected.id}
                          ref={(node) => {
                            mediaRef.current = node;
                          }}
                          className="w-full"
                          controls
                          preload="metadata"
                          src={api.mediaUrl(episode.id, selected.id)}
                          onLoadedMetadata={(event) => {
                            const value = event.currentTarget.duration;
                            setDuration(
                              Number.isFinite(value) && value > 0
                                ? value
                                : (episode.duration_s ?? 0),
                            );
                          }}
                          onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
                        />
                      </div>
                    )}
                    <div className="text-sm text-fg-muted">
                      <span className="font-medium text-fg">{selected.key}</span> ·{" "}
                      {sourceKindLabel(selected.kind)} · {sourceDetail(selected)}
                    </div>
                  </div>
                ) : (
                  <EmptyState
                    title="Nothing to play yet"
                    description="Ingest a bundle to create angle and microphone sources."
                    icon={<Film size={28} />}
                  />
                )}
              </CardBody>
            </Card>

            <Card variant="bordered" padding="none">
              <CardHeader title="Sources" />
              <CardBody>
                {episode.sources.length === 0 ? (
                  <EmptyState title="No sources" description="Re-ingest the episode." />
                ) : (
                  <div className="space-y-2">
                    {episode.sources.map((source) => (
                      <SourceButton
                        key={source.id}
                        source={source}
                        selected={source.id === selectedId}
                        onSelect={() => setSelectedId(source.id)}
                        onReclassify={(kind) => void reclassifySource(source, kind)}
                        busy={sourceKindBusyId === source.id}
                      />
                    ))}
                  </div>
                )}
                {sourceKindError ? (
                  <p role="alert" className="mt-2 text-sm text-danger-700">
                    {sourceKindError}
                  </p>
                ) : null}
              </CardBody>
            </Card>
          </div>

          <div className="mt-4 space-y-4">
            <AnalysisPanel
              loading={analysisLoading}
              jobs={jobs}
              outputs={{
                detect_faces: tracks.length > 0,
                diarize_episode: turns.length > 0,
                embed_voices: analyzeSucceeded && turns.length > 0,
                detect_asd: turns.some((turn) => turn.asd_score != null),
              }}
              onEnqueue={(kind) => enqueue(kind)}
            />
            <Timeline
              loading={analysisLoading}
              duration={duration}
              currentTime={currentTime}
              tracks={tracks}
              turns={turns}
              sources={episode.sources}
              selectedSourceId={selectedId}
              onSeek={seek}
            />
            <EpisodeStatsPanel episodeId={episode.id} />
            <TranscriptPanel
              key={episode.id}
              episodeId={episode.id}
              onSeek={seek}
              onRunTranscription={() => void enqueue("transcribe")}
            />
            <FaceGallery
              loading={analysisLoading}
              tracks={tracks}
              selectedSourceId={selectedId}
              onSelect={(track) => seek((track.start_s + track.end_s) / 2)}
            />
            {analysisError ? (
              <p role="alert" className="text-sm text-danger-700">
                Could not load tracks and turns. The analysis routes are available; retry after the
                queue finishes.
              </p>
            ) : null}
          </div>
        </>
      ) : null}

      <Dialog
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          if (!next) {
            setFormError(null);
          }
        }}
        title="Re-ingest episode"
        description="Re-ingest the episode."
        footer={
          <>
            <Button variant="secondary" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button onClick={() => void reingest()} loading={saving}>
              Re-ingest
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <p className="text-sm text-fg-muted">The stored files will be checked again.</p>
          {formError ? (
            <p role="alert" className="text-sm text-danger-700">
              {formError}
            </p>
          ) : null}
        </div>
      </Dialog>

      <ConfirmDialog
        open={deleteOpen}
        onOpenChange={closeDelete}
        title={episode ? `Delete ${episode.title}?` : "Delete episode?"}
        description="This permanently deletes the episode. Its master files and analysis are removed from storage, and its face tracks, speaker turns, identity matches, match history, labels and edit project are deleted. Voiceprints and faceprints enrolled from this episode stay on the show, and job history is kept without the link to this episode."
        error={deleteError ? <p className="text-sm text-danger">{deleteError}</p> : undefined}
        confirmLabel="Delete episode"
        loading={deleting}
        onConfirm={() => void confirmDelete()}
      />
    </PageLayout>
  );
}

interface SourceButtonProps {
  source: Source;
  selected: boolean;
  onSelect: () => void;
  onReclassify: (kind: "mic" | "mixed") => void;
  busy: boolean;
}

function SourceButton({ source, selected, onSelect, onReclassify, busy }: SourceButtonProps) {
  const canReclassify =
    (source.kind === "mic" || source.kind === "mixed") && !isSynthesizedMix(source);
  return (
    <div
      className={cn(
        "rounded-lg border px-3 py-2 transition-colors",
        selected ? "border-accent-500 bg-accent-500/10" : "border-border hover:border-accent-500",
      )}
    >
      <button type="button" onClick={onSelect} className="focus-ring w-full rounded-sm text-left">
        <span className="flex items-center justify-between gap-2">
          <span className="truncate text-sm font-medium text-fg">{source.key}</span>
          <StatusBadge
            status={source.kind}
            label={sourceKindLabel(source.kind)}
            toneMap={{ angle: "info", mic: "neutral", mixed: "warning" }}
          />
        </span>
        <span className="mt-0.5 block text-xs text-fg-muted">{sourceDetail(source)}</span>
      </button>
      {canReclassify ? (
        <label className="mt-1.5 flex items-center gap-2 text-xs text-fg-muted">
          Audio role
          <Select
            aria-label={`Audio role for ${source.key}`}
            value={source.kind}
            disabled={busy}
            onChange={(event) => onReclassify(event.target.value as "mic" | "mixed")}
          >
            <option value="mic">Microphone</option>
            <option value="mixed">Program mix</option>
          </Select>
          {busy ? <span>Updating…</span> : null}
        </label>
      ) : null}
    </div>
  );
}
