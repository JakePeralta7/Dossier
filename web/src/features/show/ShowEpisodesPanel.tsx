import {
  type BadgeVariant,
  Button,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  Field,
  Input,
  StatusBadge,
} from "@ui";
import { Clapperboard, Clock, Pencil, Plus, Trash2 } from "lucide-react";
import { Link } from "react-router-dom";
import { formatDateTime, formatDuration } from "../../api/format";
import type { Episode, Season } from "../../api/types";
import { formatRelativeTime } from "../timeline/jobPresentation";
import type { EpisodeSearch } from "./useEpisodeSearch";

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: "neutral",
  ingesting: "warning",
  ready: "success",
  failed: "danger",
};

export interface ShowEpisodesPanelProps {
  showId: string;
  episodes: Episode[];
  seasons: Season[];
  episodeTotal: number;
  duplicateNotice: { id: string; title: string } | null;
  search: EpisodeSearch;
  onOpenUpload: () => void;
  onOpenNewSeason: () => void;
  onOpenRenameSeason: (season: Season) => void;
  onOpenDeleteSeason: (season: Season) => void;
}

/** The Episodes tab: search box, season groups, unseasoned bucket and roster link. */
export function ShowEpisodesPanel({
  showId,
  episodes,
  seasons,
  episodeTotal,
  duplicateNotice,
  search,
  onOpenUpload,
  onOpenNewSeason,
  onOpenRenameSeason,
  onOpenDeleteSeason,
}: ShowEpisodesPanelProps) {
  const {
    search: episodeSearch,
    setSearch,
    searchTerm: episodeSearchTerm,
    visibleEpisodes,
    seasonGroups,
    unseasonedEpisodes,
  } = search;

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

  return (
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
                <Button variant="secondary" size="sm" onClick={onOpenNewSeason}>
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
                  <Button onClick={onOpenUpload}>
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
                      onChange={(event) => setSearch(event.target.value)}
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
                    <Button type="button" variant="ghost" size="sm" onClick={() => setSearch("")}>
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
                          onClick={() => onOpenRenameSeason(season)}
                        >
                          <Pencil size={14} /> Rename
                        </Button>
                        <Button
                          variant="danger-outline"
                          size="sm"
                          onClick={() => onOpenDeleteSeason(season)}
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
            <Link
              className="text-sm text-accent-600 hover:underline"
              to={`/shows/${showId}/people`}
            >
              Open roster
            </Link>
          </CardBody>
        </Card>
      </div>
    </>
  );
}
