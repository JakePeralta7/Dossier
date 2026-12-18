import { useMutation, useQuery } from "@tanstack/react-query";
import {
  type BadgeVariant,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  ConfirmDialog,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
  Select,
  StatusBadge,
  TabItem,
  TabList,
  TabPanel,
  Tabs,
} from "@ui";
import {
  Clapperboard,
  Clock,
  Download,
  FileUp,
  FolderOpen,
  Pencil,
  Plus,
  Trash2,
} from "lucide-react";
import { lazy, type ReactNode, Suspense, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import { formatDateTime, formatDuration } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { Episode, Season } from "../api/types";
import { resolveWidgetSlots, type WidgetA11yContract, type WidgetSlot } from "../core/registry";
import { useShowDialogs } from "../features/show/useShowDialogs";
import { formatRelativeTime } from "../features/timeline/jobPresentation";

// Tab panels load on first open, after the ShowPage route chunk itself: the
// resources and stats surfaces stay out of the show page's initial chunk.
const ResourcesPanel = lazy(() =>
  import("../features/resources/ResourcesPanel").then((module) => ({
    default: module.ResourcesPanel,
  })),
);
const ShowStatsPanel = lazy(() =>
  import("../features/stats/StatsPanel").then((module) => ({
    default: module.ShowStatsPanel,
  })),
);
/** Render context for the ShowPage tab slots (episodes panel is page-owned JSX). */
export interface ShowTabRenderContext {
  showId: string;
  seasons: Season[];
  episodesPanel: ReactNode;
}

/** Declared ShowPage tab slot: keepMounted preserves the prior panel semantics. */
export interface ShowTabSlot extends WidgetSlot<ShowTabRenderContext> {
  keepMounted: boolean;
  render: (context: ShowTabRenderContext) => ReactNode;
}

const SHOW_TAB_A11Y: WidgetA11yContract = {
  headingLevel: 2,
  keyboard: ["tabs"],
  motion: "none",
  liveRegion: "none",
};

/**
 * Ordered ShowPage tab slots. TabList items, panels and their keepMounted/lazy
 * boundaries all derive from this list; Episodes stays mounted so search text
 * and results survive switching tabs, while Resources/Stats stay lazy and
 * unmounted until opened.
 */
export const SHOW_TAB_SLOTS: readonly ShowTabSlot[] = [
  {
    id: "episodes",
    label: "Episodes",
    order: 10,
    keepMounted: true,
    a11y: SHOW_TAB_A11Y,
    render: (context) => context.episodesPanel,
  },
  {
    id: "resources",
    label: "Resources",
    order: 20,
    keepMounted: false,
    a11y: SHOW_TAB_A11Y,
    render: (context) => (
      <Suspense fallback={<Loading label="Loading resources…" />}>
        <ResourcesPanel showId={context.showId} />
      </Suspense>
    ),
  },
  {
    id: "stats",
    label: "Stats",
    order: 30,
    keepMounted: false,
    a11y: SHOW_TAB_A11Y,
    render: (context) => (
      <Suspense fallback={<Loading label="Loading statistics…" />}>
        <ShowStatsPanel showId={context.showId} seasons={context.seasons} />
      </Suspense>
    ),
  },
];

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: "neutral",
  ingesting: "warning",
  ready: "success",
  failed: "danger",
};

export function ShowPage() {
  const { id = "" } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const showQuery = useQuery({
    queryKey: QUERY_KEYS.shows.detail(id),
    queryFn: ({ signal }) => api.getShow(id, signal),
    enabled: Boolean(id),
  });
  const episodesQuery = useQuery({
    queryKey: QUERY_KEYS.shows.episodes(id),
    queryFn: ({ signal }) => api.listEpisodes(id, 100, 0, signal),
    enabled: Boolean(id),
  });
  const seasonsQuery = useQuery({
    queryKey: QUERY_KEYS.shows.seasons(id),
    queryFn: ({ signal }) => api.listSeasons(id, signal),
    enabled: Boolean(id),
  });
  const show = showQuery.data ?? null;
  const episodes = episodesQuery.data?.items ?? [];
  const seasons = seasonsQuery.data ?? [];
  const episodeTotal = episodesQuery.data?.total ?? 0;
  const loading = showQuery.isPending || episodesQuery.isPending || seasonsQuery.isPending;
  const error = showQuery.error ?? episodesQuery.error ?? seasonsQuery.error;

  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState<string | null>(null);
  const [episodeSearch, setEpisodeSearch] = useState("");

  const load = async () => {
    await Promise.all([showQuery.refetch(), episodesQuery.refetch(), seasonsQuery.refetch()]);
  };
  const dialogs = useShowDialogs({ showId: id, reload: load, navigate });
  const {
    upload: {
      open,
      title,
      season: uploadSeason,
      newSeasonName: uploadNewSeasonName,
      files,
      saving,
      progress: uploadProgress,
      error: formError,
      duplicate: duplicateNotice,
    },
    newSeason: {
      open: newSeasonOpen,
      name: newSeasonName,
      error: newSeasonError,
      creating: creatingSeason,
    },
    rename: { season: seasonToRename, name: renameName, error: renameError, renaming },
    delete: { season: seasonToDelete, deleting: deletingSeason, error: deleteSeasonError },
  } = dialogs.state;
  const uploadCap = dialogs.uploadCap;
  const exportPensieveMut = useMutation({
    mutationFn: () => api.exportShowPensieve(id),
  });

  const exportToPensieve = async () => {
    setExportNote(null);
    setExporting(true);
    try {
      await exportPensieveMut.mutateAsync();
      setExportNote("Pensieve export queued.");
    } catch (err) {
      setExportNote(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(false);
    }
  };

  // Client-side only: the loaded episode page (already fetched above) is
  // filtered by title; no new endpoint and no refetch per keystroke.
  const episodeSearchTerm = episodeSearch.trim().toLocaleLowerCase();
  const visibleEpisodes = episodeSearchTerm
    ? episodes.filter((episode) => episode.title.toLocaleLowerCase().includes(episodeSearchTerm))
    : episodes;
  const seasonGroups = seasons.map((season) => ({
    season,
    items: visibleEpisodes.filter((episode) => episode.season_id === season.id),
  }));
  const knownSeasonIds = new Set(seasons.map((season) => season.id));
  const unseasonedEpisodes = visibleEpisodes.filter(
    (episode) => !episode.season_id || !knownSeasonIds.has(episode.season_id),
  );

  const episodeRow = (episode: Episode) => {
    const addedLabel = formatRelativeTime(episode.created_at) ?? formatDateTime(episode.created_at);
    return (
      <div
        key={episode.id}
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border px-4 py-3 transition-colors hover:border-accent-500"
      >
        <Link to={`/episodes/${episode.id}`} className="min-w-0 flex-1">
          <p className="truncate font-medium text-fg">{episode.title || "Untitled episode"}</p>
          <p className="flex flex-wrap items-center gap-1 text-xs text-fg-muted">
            <Clock aria-hidden="true" size={12} className="shrink-0" />
            <span>{formatDuration(episode.duration_s)}</span>
            {addedLabel ? <span>· Added {addedLabel}</span> : null}
          </p>
        </Link>
        <div className="flex min-w-0 flex-wrap items-center justify-end gap-2">
          <StatusBadge status={episode.status} toneMap={EPISODE_TONES} />
          <Button asChild variant="secondary" size="sm">
            <Link to={`/episodes/${episode.id}/editor`}>
              <Clapperboard size={15} /> Open in editor
            </Link>
          </Button>
        </div>
      </div>
    );
  };
  const showTabContext: ShowTabRenderContext = {
    showId: id,
    seasons,
    episodesPanel: (
      <>
        {duplicateNotice ? (
          <p role="status" className="mb-4 text-sm text-fg-muted">
            That program file is already imported as{" "}
            <Link to={`/episodes/${duplicateNotice.id}`} className="font-medium text-fg underline">
              {duplicateNotice.title}
            </Link>{" "}
            — nothing was imported and analysis was not restarted.
          </p>
        ) : null}
        <div className="grid gap-4 lg:grid-cols-2">
          <Card variant="bordered" padding="none" className="lg:col-span-2">
            <CardHeader
              title="Episodes"
              actions={
                <div className="flex flex-col items-end gap-2 sm:flex-row sm:items-center">
                  <span className="text-sm text-fg-muted">{episodeTotal} total</span>
                  <Button variant="secondary" size="sm" onClick={() => dialogs.openNewSeason()}>
                    <Plus size={15} /> New season
                  </Button>
                </div>
              }
            />
            <CardBody>
              {episodes.length === 0 && seasons.length === 0 ? (
                <EmptyState
                  title="No episodes"
                  description="Upload a bundle of angles and microphones."
                  action={
                    <Button onClick={() => dialogs.openUpload()}>
                      <Plus size={16} /> Add an episode
                    </Button>
                  }
                />
              ) : (
                <div className="space-y-6">
                  <div className="max-w-sm">
                    <Field label="Search episodes">
                      <Input
                        value={episodeSearch}
                        onChange={(event) => setEpisodeSearch(event.target.value)}
                        placeholder="Filter by title"
                      />
                    </Field>
                    <p className="mt-1 text-xs text-fg-muted">
                      Searches the first 100 episodes loaded on this page.
                    </p>
                  </div>
                  {episodeSearchTerm && visibleEpisodes.length === 0 ? (
                    <p
                      role="status"
                      className="flex flex-wrap items-center gap-2 text-sm text-fg-muted"
                    >
                      <span>No episodes match “{episodeSearch.trim()}”.</span>
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setEpisodeSearch("")}
                      >
                        Clear search
                      </Button>
                    </p>
                  ) : null}
                  {(episodeSearchTerm
                    ? seasonGroups.filter((group) => group.items.length > 0)
                    : seasonGroups
                  ).map(({ season, items }) => (
                    <section key={season.id} aria-label={season.name}>
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold text-fg">
                          {season.name}{" "}
                          <span className="font-normal text-fg-muted">
                            ({episodeSearchTerm ? items.length : season.episode_count} episode
                            {(episodeSearchTerm ? items.length : season.episode_count) === 1
                              ? ""
                              : "s"}
                            )
                          </span>
                        </h3>
                        <div className="flex flex-wrap items-center gap-2">
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => dialogs.openRenameSeason(season)}
                          >
                            <Pencil size={14} /> Rename
                          </Button>
                          <Button
                            variant="danger-outline"
                            size="sm"
                            onClick={() => dialogs.openDeleteSeason(season)}
                          >
                            <Trash2 size={14} /> Delete
                          </Button>
                        </div>
                      </div>
                      {items.length > 0 ? (
                        <div className="space-y-2">{items.map(episodeRow)}</div>
                      ) : (
                        <p className="text-sm text-fg-muted">No episodes in this season yet.</p>
                      )}
                    </section>
                  ))}
                  {unseasonedEpisodes.length > 0 ? (
                    <section aria-label="Needs season">
                      <div className="mb-2">
                        <h3 className="text-sm font-semibold text-fg">
                          Needs season{" "}
                          <span className="font-normal text-fg-muted">
                            ({unseasonedEpisodes.length} episode
                            {unseasonedEpisodes.length === 1 ? "" : "s"})
                          </span>
                        </h3>
                      </div>
                      <div className="space-y-2">{unseasonedEpisodes.map(episodeRow)}</div>
                    </section>
                  ) : null}
                </div>
              )}
            </CardBody>
          </Card>

          <Card variant="bordered" padding="none">
            <CardHeader title="Roster" description="People, voiceprints, seats and consent." />
            <CardBody>
              <Link className="text-sm text-accent-600 hover:underline" to={`/shows/${id}/people`}>
                Open roster
              </Link>
            </CardBody>
          </Card>
        </div>
      </>
    ),
  };
  const showTabs = resolveWidgetSlots(SHOW_TAB_SLOTS, showTabContext);

  return (
    <PageLayout
      title={show?.name ?? "Show"}
      subtitle={show ? `Language ${show.language.toUpperCase()}` : "Show"}
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs items={[{ label: "Shows", to: "/shows" }, { label: show?.name ?? "Show" }]} />
      }
      actions={
        <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:flex-wrap sm:items-center">
          <Button variant="secondary" onClick={() => void exportToPensieve()} loading={exporting}>
            <Download size={16} /> Export to Pensieve
          </Button>
          <Button onClick={() => dialogs.openUpload()}>
            <Plus size={16} /> New episode
          </Button>
        </div>
      }
    >
      {loading ? (
        <Loading label="Loading show…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : (
        <Tabs defaultActiveTab="episodes" label="Show sections">
          <TabList>
            {showTabs.map((tab) => (
              <TabItem key={tab.id} id={tab.id}>
                {tab.label}
              </TabItem>
            ))}
          </TabList>
          {showTabs.map((tab) => (
            <TabPanel key={tab.id} id={tab.id} keepMounted={tab.keepMounted}>
              {tab.render(showTabContext)}
            </TabPanel>
          ))}
        </Tabs>
      )}

      <input
        ref={dialogs.fileInputRef}
        type="file"
        multiple
        className="sr-only"
        onChange={dialogs.chooseFiles}
      />
      <input
        ref={dialogs.folderInputRef}
        type="file"
        multiple
        className="sr-only"
        onChange={dialogs.chooseFiles}
      />

      <Dialog
        open={open}
        onOpenChange={(next) => dialogs.closeUpload(next)}
        title="New episode"
        description="Upload the camera angles and microphone files."
        maxWidth="max-w-2xl"
        footer={
          <>
            <Button variant="secondary" onClick={() => dialogs.closeUpload(false)}>
              {saving ? "Cancel upload" : "Cancel"}
            </Button>
            <Button onClick={() => void dialogs.submitUpload()} loading={saving}>
              Ingest episode
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <Field label="Title" hint="Optional; defaults to the bundle or file name.">
            <Input value={title} onChange={(event) => dialogs.setUploadTitle(event.target.value)} />
          </Field>

          <Field label="Season" hint="New episodes must belong to a season.">
            <Select
              value={uploadSeason}
              onChange={(event) => dialogs.setUploadSeason(event.target.value)}
            >
              <option value="">Select a season</option>
              {seasons.map((season) => (
                <option key={season.id} value={season.id}>
                  {season.name}
                </option>
              ))}
              <option value="__new__">New season…</option>
            </Select>
          </Field>

          {uploadSeason === "__new__" ? (
            <Field label="New season name">
              <Input
                value={uploadNewSeasonName}
                onChange={(event) => dialogs.setUploadNewSeasonName(event.target.value)}
                placeholder="Season 7"
              />
            </Field>
          ) : null}

          <div className="space-y-2">
            <p className="text-sm font-medium text-fg">Upload</p>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => dialogs.fileInputRef.current?.click()}
              >
                <FileUp size={15} /> Choose files
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => dialogs.folderInputRef.current?.click()}
              >
                <FolderOpen size={15} /> Choose folder
              </Button>
            </div>
            {uploadCap &&
            Number.isFinite(uploadCap.upload_max_bytes) &&
            Number.isFinite(uploadCap.upload_max_files) ? (
              <p className="text-xs text-fg-faint">
                Up to {(uploadCap.upload_max_bytes / 1024 ** 3).toFixed(1)} GiB per upload, up to{" "}
                {uploadCap.upload_max_files} files.
              </p>
            ) : null}
            {saving && uploadProgress !== null ? (
              <div className="space-y-1">
                <p role="status" className="text-xs text-fg-muted">
                  Uploading… {uploadProgress}%
                </p>
                <div
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={uploadProgress}
                  className="h-1.5 overflow-hidden rounded-full bg-bg-muted"
                >
                  <div
                    className="h-full bg-accent-500 transition-[width]"
                    style={{ width: `${Math.max(0, Math.min(100, uploadProgress))}%` }}
                  />
                </div>
              </div>
            ) : null}
            {files.length > 0 ? (
              <div className="rounded-md border border-border bg-bg-inset p-3 text-xs text-fg-muted">
                <p className="font-medium text-fg">
                  {files.length} file{files.length === 1 ? "" : "s"} selected
                </p>
                <ul className="mt-1 space-y-0.5">
                  {files.slice(0, 6).map((file) => (
                    <li key={`${file.webkitRelativePath}-${file.name}`} className="truncate">
                      {file.webkitRelativePath || file.name}
                    </li>
                  ))}
                  {files.length > 6 ? <li>…and {files.length - 6} more</li> : null}
                </ul>
              </div>
            ) : (
              <p className="text-xs text-fg-faint">
                Folder uploads keep their <code>angles/</code> and <code>audio/</code> layout.
              </p>
            )}
          </div>

          {formError ? (
            <p role="alert" className="text-sm text-danger-700">
              {formError}
            </p>
          ) : null}
        </div>
      </Dialog>

      <Dialog
        open={newSeasonOpen}
        onOpenChange={dialogs.closeNewSeason}
        title="New season"
        description="Season names are unique per show."
        footer={
          <>
            <Button variant="secondary" onClick={() => dialogs.closeNewSeason(false)}>
              Cancel
            </Button>
            <Button onClick={() => void dialogs.submitNewSeason()} loading={creatingSeason}>
              Create season
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <Field label="Season name">
            <Input
              value={newSeasonName}
              onChange={(event) => dialogs.setNewSeasonName(event.target.value)}
              placeholder="Season 7"
              autoFocus
            />
          </Field>
          {newSeasonError ? (
            <p role="alert" className="text-sm text-danger-700">
              {newSeasonError}
            </p>
          ) : null}
        </div>
      </Dialog>

      <Dialog
        open={seasonToRename !== null}
        onOpenChange={dialogs.closeRenameSeason}
        title="Rename season"
        footer={
          <>
            <Button variant="secondary" onClick={() => dialogs.closeRenameSeason(false)}>
              Cancel
            </Button>
            <Button onClick={() => void dialogs.submitRenameSeason()} loading={renaming}>
              Rename season
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <Field label="Season name">
            <Input
              value={renameName}
              onChange={(event) => dialogs.setRenameName(event.target.value)}
              autoFocus
            />
          </Field>
          {renameError ? (
            <p role="alert" className="text-sm text-danger-700">
              {renameError}
            </p>
          ) : null}
        </div>
      </Dialog>

      <ConfirmDialog
        open={seasonToDelete !== null}
        onOpenChange={dialogs.closeDeleteSeason}
        title={seasonToDelete ? `Delete ${seasonToDelete.name}?` : "Delete season?"}
        description="Episodes in this season become unseasoned and are not deleted."
        error={
          deleteSeasonError ? <p className="text-sm text-danger">{deleteSeasonError}</p> : undefined
        }
        confirmLabel="Delete season"
        loading={deletingSeason}
        onConfirm={() => void dialogs.confirmDeleteSeason()}
      />

      {exportNote ? (
        <p role="status" className="mt-4 text-sm text-fg-muted">
          {exportNote}
        </p>
      ) : null}
    </PageLayout>
  );
}
