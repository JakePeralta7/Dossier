import { useQuery } from "@tanstack/react-query";
import { Button, Card, CardBody, CardHeader, cn, EmptyState, Loading } from "@ui";
import { ChevronDown, ChevronRight, Download } from "lucide-react";
import { useState } from "react";
import { ApiError, api } from "../../api/client";
import { formatTimestamp, speakerLabel } from "../../api/format";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Transcript } from "../../api/types";
import { useDelayedLoading } from "../../components/useDelayedLoading";

export interface TranscriptPanelProps {
  episodeId: string;
  /** Seeks the episode player to a segment start (EpisodePage's seek). */
  onSeek: (seconds: number) => void;
  /**
   * Enqueues a transcription job (EpisodePage's analysis enqueue). When
   * provided, the "No transcript yet" state offers a Run transcription
   * action instead of being a dead end.
   */
  onRunTranscription?: () => void;
}

const MAX_RENDERED_ROWS = 200;

/**
 * Collapsible transcript under the timeline. The stored transcript loads
 * lazily on first expand (never on page load), renders at most
 * {@link MAX_RENDERED_ROWS} segments with a count note, and seeks playback
 * when a row is clicked.
 */
export function TranscriptPanel({ episodeId, onSeek, onRunTranscription }: TranscriptPanelProps) {
  const [open, setOpen] = useState(false);
  // Lazy on first expand: the query is enabled only while open, and the
  // 30s cache keeps a reopen from refetching a loaded transcript.
  const transcriptQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.transcript(episodeId),
    queryFn: ({ signal }) => api.getTranscript(episodeId, signal),
    enabled: open,
    retry: false,
  });
  const transcript: Transcript | null = transcriptQuery.data ?? null;
  const loading = transcriptQuery.isFetching;
  // A 404 means transcription simply has not run for this episode yet; that
  // is an empty state, not a failure (and the backend detail would leak a
  // Python UUID repr if shown verbatim).
  const missing = transcriptQuery.error instanceof ApiError && transcriptQuery.error.status === 404;
  const error =
    transcriptQuery.error && !missing
      ? transcriptQuery.error instanceof Error
        ? transcriptQuery.error.message
        : "Could not load the transcript."
      : null;
  const showSpinner = useDelayedLoading(loading);

  const load = async () => {
    await transcriptQuery.refetch();
  };

  const toggle = () => {
    setOpen((next) => !next);
  };

  const segments = transcript?.segments ?? [];
  const visible = segments.slice(0, MAX_RENDERED_ROWS);

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Transcript"
        description="Stored transcript. Click a segment to seek."
        actions={
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-expanded={open}
            aria-controls={open ? "episode-transcript-body" : undefined}
            aria-label={open ? "Hide transcript" : "Show transcript"}
            onClick={toggle}
          >
            {open ? (
              <ChevronDown size={14} className="text-fg-subtle" />
            ) : (
              <ChevronRight size={14} className="text-fg-subtle" />
            )}
            <span>{open ? "Hide" : "Show"}</span>
          </Button>
        }
      />
      {open ? (
        <CardBody>
          <div id="episode-transcript-body" aria-busy={loading || undefined} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              {transcript ? (
                <p className="text-sm text-fg-muted">
                  {`${segments.length} segment${segments.length === 1 ? "" : "s"}`}
                </p>
              ) : null}
              {segments.length > 0 ? (
                <a
                  href={api.captionsUrl(episodeId)}
                  className="flex items-center gap-1.5 text-sm font-medium text-accent-600 hover:underline"
                >
                  <Download size={14} /> Download SRT
                </a>
              ) : null}
            </div>
            {loading ? (
              showSpinner ? (
                <Loading label="Loading transcript…" />
              ) : null
            ) : missing ? (
              <EmptyState
                title="No transcript yet"
                description="Transcription has not run for this episode."
                action={
                  onRunTranscription ? (
                    <Button size="sm" onClick={() => onRunTranscription()}>
                      Run transcription
                    </Button>
                  ) : undefined
                }
              />
            ) : error ? (
              <div className="space-y-2">
                <p role="alert" className="text-sm text-danger-700">
                  {error}
                </p>
                <Button size="sm" variant="secondary" onClick={() => void load()}>
                  Retry
                </Button>
              </div>
            ) : transcript && segments.length === 0 ? (
              <EmptyState title="No transcript segments" />
            ) : transcript ? (
              <div className="space-y-2">
                <ul className="max-h-96 divide-y divide-border overflow-y-auto rounded-lg border border-border bg-bg-inset">
                  {visible.map((segment, index) => (
                    <li key={`${segment.start_s}-${segment.end_s}-${index}`} className="list-none">
                      <button
                        type="button"
                        onClick={() => onSeek(segment.start_s)}
                        aria-label={`Seek to ${formatTimestamp(segment.start_s)} to ${formatTimestamp(segment.end_s)}${segment.speaker ? `, ${speakerLabel(segment.speaker)}` : ""}: ${segment.text}`}
                        className={cn(
                          "flex w-full items-baseline gap-3 px-3 py-2 text-left transition-colors",
                          "focus-ring hover:bg-bg-muted",
                        )}
                      >
                        <span className="shrink-0 text-xs tabular-nums text-fg-subtle">
                          {formatTimestamp(segment.start_s)}–{formatTimestamp(segment.end_s)}
                        </span>
                        {segment.speaker ? (
                          <span className="shrink-0 text-xs font-medium text-fg">
                            {speakerLabel(segment.speaker)}
                          </span>
                        ) : null}
                        <span className="min-w-0 flex-1 text-sm text-fg">{segment.text}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                {segments.length > MAX_RENDERED_ROWS ? (
                  <p className="text-xs text-fg-muted">
                    Showing {MAX_RENDERED_ROWS} of {segments.length} segments.
                  </p>
                ) : null}
              </div>
            ) : null}
          </div>
        </CardBody>
      ) : null}
    </Card>
  );
}
