import {
  Breadcrumbs,
  Button,
  ConfirmDialog,
  Dialog,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
  Select,
  TabItem,
  TabList,
  TabPanel,
  Tabs,
} from "@ui";
import { Clapperboard, Download, FileUp, FolderOpen, Plus } from "lucide-react";
import { lazy, type ReactNode, Suspense } from "react";
import { useNavigate, useParams } from "react-router-dom";
import type { Season } from "../api/types";
import { showTrail } from "../components/breadcrumbs";
import { resolveWidgetSlots, type WidgetA11yContract, type WidgetSlot } from "../core/registry";
import { ShowEpisodesPanel } from "../features/show/ShowEpisodesPanel";
import { useEpisodeSearch } from "../features/show/useEpisodeSearch";
import { useShowDialogs } from "../features/show/useShowDialogs";
import { useShowExport } from "../features/show/useShowExport";
import { useShowPageData } from "../features/show/useShowPageData";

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

export function ShowPage() {
  const { id = "" } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const data = useShowPageData(id);
  const { show, seasons, loading, error, load } = data;
  const search = useEpisodeSearch(data.episodes, data.seasons);
  const { exporting, exportNote, exportRosterBundle } = useShowExport(id);
  const dialogs = useShowDialogs({ showId: id, reload: data.load, navigate });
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

  const showTabContext: ShowTabRenderContext = {
    showId: id,
    seasons: data.seasons,
    episodesPanel: (
      <ShowEpisodesPanel
        showId={id}
        episodes={data.episodes}
        seasons={data.seasons}
        episodeTotal={data.episodeTotal}
        duplicateNotice={duplicateNotice}
        search={search}
        onOpenUpload={dialogs.openUpload}
        onOpenNewSeason={dialogs.openNewSeason}
        onOpenRenameSeason={dialogs.openRenameSeason}
        onOpenDeleteSeason={dialogs.openDeleteSeason}
      />
    ),
  };
  const showTabs = resolveWidgetSlots(SHOW_TAB_SLOTS, showTabContext);

  return (
    <PageLayout
      title={show?.name ?? "Show"}
      subtitle={show ? `Language ${show.language.toUpperCase()}` : "Show"}
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      breadcrumbs={<Breadcrumbs items={showTrail(show)} />}
      actions={
        <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:flex-wrap sm:items-center">
          <Button variant="secondary" onClick={() => void exportRosterBundle()} loading={exporting}>
            <Download size={16} /> Export roster bundle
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
