import { useState } from 'react';
import { ChevronDown, ChevronRight, Download } from 'lucide-react';
import { api } from '../../api/client';
import { speakerLabel } from '../../api/format';
import type { Transcript } from '../../api/types';
import { Button, Card, CardBody, CardHeader, EmptyState, Loading, cn } from '@ui';

export interface TranscriptPanelProps {
  episodeId: string;
  /** Seeks the episode player to a segment start (EpisodePage's seek). */
  onSeek: (seconds: number) => void;
}

const MAX_RENDERED_ROWS = 200;

/**
 * Collapsible transcript under the timeline. The stored transcript loads
 * lazily on first expand (never on page load), renders at most
 * {@link MAX_RENDERED_ROWS} segments with a count note pointing at the SRT
 * download for the rest, and seeks playback when a row is clicked.
 */
export function TranscriptPanel({ episodeId, onSeek }: TranscriptPanelProps) {
  const [open, setOpen] = useState(false);
  const [transcript, setTranscript] = useState<Transcript | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setTranscript(await api.getTranscript(episodeId));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the transcript.');
    } finally {
      setLoading(false);
    }
  };

  const toggle = () => {
    const next = !open;
    setOpen(next);
    if (next && transcript === null && !loading) {
      void load();
    }
  };

  const segments = transcript?.segments ?? [];
  const visible = segments.slice(0, MAX_RENDERED_ROWS);

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Transcript"
        description="Captions from the transcription job. Expand to read segments; click one to seek."
        actions={
          <button
            type="button"
            aria-expanded={open}
            aria-controls="episode-transcript-body"
            aria-label={open ? 'Hide transcript' : 'Show transcript'}
            onClick={toggle}
            className="flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1 text-sm text-fg transition-colors hover:bg-bg-inset focus:outline-none focus:ring-1 focus:ring-accent-500/40"
          >
            {open ? (
              <ChevronDown size={14} className="text-fg-subtle" />
            ) : (
              <ChevronRight size={14} className="text-fg-subtle" />
            )}
            <span>{open ? 'Hide' : 'Show'}</span>
          </button>
        }
      />
      {open ? (
        <CardBody>
          <div id="episode-transcript-body" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-sm text-fg-muted">
                {transcript
                  ? `${segments.length} segment${segments.length === 1 ? '' : 's'}`
                  : 'Segments appear here once loaded.'}
              </p>
              <a
                href={api.captionsUrl(episodeId)}
                className="flex items-center gap-1.5 text-sm font-medium text-accent-600 hover:underline"
              >
                <Download size={14} /> Download SRT
              </a>
            </div>
            {loading ? (
              <Loading label="Loading transcript…" />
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
              <EmptyState
                title="No transcript segments"
                description="The stored transcript has no segments yet. Run transcription to create captions."
              />
            ) : transcript ? (
              <div className="space-y-2">
                <ul className="max-h-96 divide-y divide-border overflow-y-auto rounded-lg border border-border bg-bg-inset">
                  {visible.map((segment, index) => (
                    <li
                      key={`${segment.start_s}-${segment.end_s}-${index}`}
                      className="list-none"
                    >
                      <button
                        type="button"
                        onClick={() => onSeek(segment.start_s)}
                        aria-label={`Seek to ${formatTime(segment.start_s)}: ${segment.text}`}
                        className={cn(
                          'flex w-full items-baseline gap-3 px-3 py-2 text-left transition-colors',
                          'hover:bg-bg-muted focus:outline-none focus:ring-1 focus:ring-accent-500/40',
                        )}
                      >
                        <span className="shrink-0 text-xs tabular-nums text-fg-subtle">
                          {formatTime(segment.start_s)}–{formatTime(segment.end_s)}
                        </span>
                        {segment.speaker ? (
                          <span className="shrink-0 text-xs font-medium text-fg">
                            {speakerLabel(segment.speaker)}
                          </span>
                        ) : null}
                        <span className="min-w-0 flex-1 text-sm text-fg">
                          {segment.text}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
                {segments.length > MAX_RENDERED_ROWS ? (
                  <p className="text-xs text-fg-muted">
                    Showing {MAX_RENDERED_ROWS} of {segments.length} — download SRT
                    for full transcript.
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

function formatTime(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const remainder = total % 60;
  return `${minutes}:${String(remainder).padStart(2, '0')}`;
}
