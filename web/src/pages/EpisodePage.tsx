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
import { Fragment, type ReactNode, type SyntheticEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { type AnalysisJobKind, api } from "../api/client";
import {
  formatDuration,
  isSynthesizedMix,
  isVideoSource,
  sourceDetail,
  sourceKindLabel,
} from "../api/format";
import type { EpisodeDetail, FaceTrack, Job, Source, SpeakerTurn } from "../api/types";
import { resolveWidgetSlots, type WidgetA11yContract, type WidgetSlot } from "../core/registry";
import { useEpisodePage } from "../features/episode/useEpisodePage";
import { EpisodeStatsPanel } from "../features/stats/StatsPanel";
import { AnalysisPanel } from "../features/timeline/AnalysisPanel";
import { FaceGallery } from "../features/timeline/FaceGallery";
import { PipelineStages } from "../features/timeline/jobPresentation";
import { Timeline } from "../features/timeline/Timeline";
import { TranscriptPanel } from "../features/timeline/TranscriptPanel";

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: "neutral",
  ingesting: "warning",
  ready: "success",
  failed: "danger",
};
/** Context the declared EpisodePage workspace panel slots render from. */
export interface EpisodeWorkspaceContext {
  episode: EpisodeDetail;
  jobs: Job[];
  updating: boolean;
  analysisLoading: boolean;
  analyzeSucceeded: boolean;
  tracks: FaceTrack[];
  turns: SpeakerTurn[];
  selectedId: string;
  duration: number;
  currentTime: number;
  seek: (seconds: number) => void;
  enqueue: (kind: AnalysisJobKind) => Promise<unknown>;
}
/** Declared workspace panel slot: ordered renderer over EpisodePage-owned state. */
export interface EpisodeWorkspaceSlot extends WidgetSlot<EpisodeWorkspaceContext> {
  render: (context: EpisodeWorkspaceContext) => ReactNode;
}
const EPISODE_PANEL_A11Y: WidgetA11yContract = {
  headingLevel: 2,
  keyboard: [],
  motion: "respects-reduced-motion",
  liveRegion: "none",
};
function slot(
  id: string,
  label: string,
  order: number,
  render: (context: EpisodeWorkspaceContext) => ReactNode,
  a11y: WidgetA11yContract = EPISODE_PANEL_A11Y,
): EpisodeWorkspaceSlot {
  return { id, label, order, a11y, render };
}

export const EPISODE_WORKSPACE_SLOTS: readonly EpisodeWorkspaceSlot[] = [
  slot("pipeline", "Pipeline", 10, (ctx) => (
    <PipelineStages jobs={ctx.jobs} updating={ctx.updating} />
  )),
  slot(
    "analysis",
    "Analysis",
    20,
    (ctx) => (
      <AnalysisPanel
        loading={ctx.analysisLoading}
        updating={ctx.updating}
        jobs={ctx.jobs}
        outputs={{
          detect_faces: ctx.tracks.length > 0,
          diarize_episode: ctx.turns.length > 0,
          embed_voices: ctx.analyzeSucceeded && ctx.turns.length > 0,
          detect_asd: ctx.turns.some((turn) => turn.asd_score != null),
        }}
        onEnqueue={(kind) => ctx.enqueue(kind)}
      />
    ),
    { ...EPISODE_PANEL_A11Y, liveRegion: "assertive" },
  ),
  slot("timeline", "Timeline", 30, (ctx) => (
    <Timeline
      loading={ctx.analysisLoading}
      duration={ctx.duration}
      currentTime={ctx.currentTime}
      tracks={ctx.tracks}
      turns={ctx.turns}
      sources={ctx.episode.sources}
      selectedSourceId={ctx.selectedId}
      onSeek={ctx.seek}
    />
  )),
  slot("stats", "Statistics", 40, (ctx) => <EpisodeStatsPanel episodeId={ctx.episode.id} />),
  slot(
    "transcript",
    "Transcript",
    50,
    (ctx) => (
      <TranscriptPanel
        key={ctx.episode.id}
        episodeId={ctx.episode.id}
        onSeek={ctx.seek}
        onRunTranscription={() => void ctx.enqueue("transcribe")}
      />
    ),
    { ...EPISODE_PANEL_A11Y, liveRegion: "assertive" },
  ),
  slot("faces", "Face gallery", 60, (ctx) => (
    <FaceGallery
      loading={ctx.analysisLoading}
      tracks={ctx.tracks}
      selectedSourceId={ctx.selectedId}
      onSelect={(track) => ctx.seek((track.start_s + track.end_s) / 2)}
    />
  )),
];

export function EpisodePage() {
  const { id = "" } = useParams<{ id: string }>();
  const model = useEpisodePage(id);

  const selectMedia = (node: HTMLMediaElement | null) => {
    model.mediaRef.current = node;
  };
  const handleLoadedMetadata = (event: SyntheticEvent<HTMLMediaElement>) =>
    model.onLoadedMetadata(event.currentTarget.duration);
  const handleTimeUpdate = (event: SyntheticEvent<HTMLMediaElement>) =>
    model.onTimeUpdate(event.currentTarget.currentTime);
  const showTo = model.episode ? `/shows/${model.episode.show_id}` : "/shows";
  const seasonId = model.episode?.season_id ?? "";
  const workspaceContext: EpisodeWorkspaceContext | null = model.episode
    ? { ...model, episode: model.episode }
    : null;
  const workspaceSlots = workspaceContext
    ? resolveWidgetSlots(EPISODE_WORKSPACE_SLOTS, workspaceContext)
    : [];

  return (
    <PageLayout
      title={model.episode?.title || "Episode"}
      subtitle={
        model.episode ? (
          <span className="inline-flex flex-wrap items-center gap-2">
            <StatusBadge status={model.episode.status} toneMap={EPISODE_TONES} />
            <span>{formatDuration(model.episode.duration_s)}</span>
            <span>·</span>
            <span>
              {model.episode.sources.length} source{model.episode.sources.length === 1 ? "" : "s"}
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
            { label: model.episode?.show_name ?? "Show", to: showTo },
            { label: model.episode?.season_name ?? "Needs season", to: showTo },
            { label: model.episode?.title || "Episode" },
          ]}
        />
      }
      actions={
        <div className="flex flex-col items-stretch gap-1 sm:items-end">
          <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:justify-end">
            {model.canReingest ? (
              <Button variant="secondary" onClick={() => model.setReingestOpen(true)}>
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
              loading={model.buildingProject}
              disabled={model.buildingProject || !model.episode}
              onClick={() => void model.buildProject()}
            >
              <Hammer size={15} /> Build edit project
            </Button>
            <Button
              variant="secondary"
              loading={model.exporting}
              disabled={model.exportRunning}
              onClick={() => void model.exportLabels()}
            >
              <Download size={16} /> Export labels
            </Button>
            <Button
              variant="danger-outline"
              disabled={!model.episode || model.deleting}
              onClick={model.openDelete}
            >
              <Trash2 size={16} /> Delete episode
            </Button>
            <Link
              className="text-sm text-accent-600 hover:underline"
              to={`/episodes/${id}/mapping`}
            >
              <Scissors className="mr-1 inline" size={15} /> Identity review
            </Link>
          </div>
          {model.exportError ? <InlineError>{model.exportError}</InlineError> : null}
          {model.buildError ? (
            <InlineError>{model.buildError}</InlineError>
          ) : model.buildNote ? (
            <p role="status" className="text-sm text-fg-muted">
              {model.buildNote}
            </p>
          ) : null}
        </div>
      }
    >
      {model.loading ? (
        <Loading label="Loading episode…" />
      ) : model.error ? (
        <ErrorState error={model.error} onRetry={() => void model.load()} />
      ) : model.episode ? (
        <>
          <div className="mb-4 max-w-sm space-y-2">
            <Field label="Season">
              <Select
                value={seasonId}
                disabled={model.movingSeason}
                onChange={(event) => void model.moveSeason(event.target.value)}
              >
                <option value="">No season</option>
                {seasonId && !model.seasons.some((season) => season.id === seasonId) ? (
                  <option value={seasonId}>{model.episode.season_name ?? "Season"}</option>
                ) : null}
                {model.seasons.map((season) => (
                  <option key={season.id} value={season.id}>
                    {season.name}
                  </option>
                ))}
              </Select>
            </Field>
            {model.seasonError ? <InlineError>{model.seasonError}</InlineError> : null}
          </div>
          <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <Card variant="bordered" padding="none">
              <CardHeader title="Playback" />
              <CardBody>
                {model.selected ? (
                  <div className="space-y-3">
                    {isVideoSource(model.selected) ? (
                      <video
                        key={model.selected.id}
                        ref={selectMedia}
                        className="aspect-video w-full rounded-lg bg-overlay-scrim"
                        controls
                        preload="metadata"
                        src={api.mediaUrl(model.episode.id, model.selected.id)}
                        onLoadedMetadata={handleLoadedMetadata}
                        onTimeUpdate={handleTimeUpdate}
                      />
                    ) : (
                      <div className="rounded-lg border border-border bg-bg-inset p-6">
                        <audio
                          key={model.selected.id}
                          ref={selectMedia}
                          className="w-full"
                          controls
                          preload="metadata"
                          src={api.mediaUrl(model.episode.id, model.selected.id)}
                          onLoadedMetadata={handleLoadedMetadata}
                          onTimeUpdate={handleTimeUpdate}
                        />
                      </div>
                    )}
                    <div className="text-sm text-fg-muted">
                      <span className="font-medium text-fg">{model.selected.key}</span> ·{" "}
                      {sourceKindLabel(model.selected.kind)} · {sourceDetail(model.selected)}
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
                {model.episode.sources.length === 0 ? (
                  <EmptyState title="No sources" description="Re-ingest the episode." />
                ) : (
                  <div className="space-y-2">
                    {model.episode.sources.map((source) => (
                      <SourceButton
                        key={source.id}
                        source={source}
                        selected={source.id === model.selectedId}
                        onSelect={() => model.selectSource(source.id)}
                        onReclassify={(kind) => void model.reclassifySource(source, kind)}
                        busy={model.sourceKindBusyId === source.id}
                      />
                    ))}
                  </div>
                )}
                {model.sourceKindError ? (
                  <InlineError className="mt-2">{model.sourceKindError}</InlineError>
                ) : null}
              </CardBody>
            </Card>
          </div>
          <div className="mt-4 space-y-4">
            {workspaceSlots.map((slot) => (
              <Fragment key={slot.id}>
                {slot.render(workspaceContext as EpisodeWorkspaceContext)}
              </Fragment>
            ))}
            {model.analysisError ? (
              <p role="alert" className="text-sm text-danger-700">
                Could not load tracks and turns. The analysis routes are available; retry after the
                queue finishes.
              </p>
            ) : null}
          </div>
        </>
      ) : null}
      <Dialog
        open={model.reingestOpen}
        onOpenChange={model.setReingestOpen}
        title="Re-ingest episode"
        description="Re-ingest the episode."
        footer={
          <>
            <Button variant="secondary" onClick={() => model.setReingestOpen(false)}>
              Cancel
            </Button>
            <Button onClick={() => void model.reingest()} loading={model.saving}>
              Re-ingest
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <p className="text-sm text-fg-muted">The stored files will be checked again.</p>
          {model.formError ? <InlineError>{model.formError}</InlineError> : null}
        </div>
      </Dialog>

      <ConfirmDialog
        open={model.deleteOpen}
        onOpenChange={model.closeDelete}
        title={model.episode ? `Delete ${model.episode.title}?` : "Delete episode?"}
        description="This permanently deletes the episode. Its master files and analysis are removed from storage, and its face tracks, speaker turns, identity matches, match history, labels and edit project are deleted. Voiceprints and faceprints enrolled from this episode stay on the show, and job history is kept without the link to this episode."
        error={
          model.deleteError ? <p className="text-sm text-danger">{model.deleteError}</p> : undefined
        }
        confirmLabel="Delete episode"
        loading={model.deleting}
        onConfirm={() => void model.confirmDelete()}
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

function InlineError({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <p role="alert" className={cn("text-sm text-danger-700", className)}>
      {children}
    </p>
  );
}
