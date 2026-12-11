import type { FaceTrack, Source, SpeakerTurn } from '../../api/types';
import { Card, CardBody, CardHeader, EmptyState, cn } from '@ui';

export interface TimelineProps {
  duration: number;
  currentTime: number;
  tracks: FaceTrack[];
  turns: SpeakerTurn[];
  sources: Source[];
  selectedSourceId: string;
  onSeek: (seconds: number) => void;
}

const TRACK_TONES = [
  'bg-accent-500/30 border-accent-500',
  'bg-success-500/30 border-success-500',
  'bg-warning-500/30 border-warning-500',
  'bg-danger-500/30 border-danger-500',
];

const TURN_TONES = [
  'bg-accent-500/25 border-accent-500',
  'bg-success-500/25 border-success-500',
  'bg-warning-500/25 border-warning-500',
  'bg-danger-500/25 border-danger-500',
];

export function Timeline({
  duration,
  currentTime,
  tracks,
  turns,
  sources,
  selectedSourceId,
  onSeek,
}: TimelineProps) {
  const selected = sources.find((source) => source.id === selectedSourceId) ?? null;
  const lanes = groupByCluster(
    tracks.filter((track) => track.source_id === selectedSourceId),
  );
  const turnLanes = groupByCluster(turns);
  const safeDuration = duration > 0 ? duration : 0;
  // One clamped position feeds every progressbar semantic, so a stale
  // currentTime past the duration cannot make `aria-valuetext` disagree with
  // `aria-valuenow` (for example "1:41 of 1:40").
  const safeTime = Math.max(0, Math.min(currentTime, safeDuration));

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Timeline"
        description={
          selected
            ? `Speaker lanes cover the whole episode; face lanes are for ${selected.key}. Click a block to seek.`
            : 'Speaker lanes cover the whole episode. Select an angle to see its face lanes.'
        }
      />
      <CardBody>
        {safeDuration <= 0 ? (
          <EmptyState
            title="No duration yet"
            description="Load a source or finish ingest to render the timeline."
          />
        ) : (
          <div className="space-y-4">
            <div className="flex items-center justify-between text-xs text-fg-subtle">
              <span>0:00</span>
              <span>{formatTime(safeDuration)}</span>
            </div>

            <div className="relative space-y-2 rounded-lg border border-border bg-bg-inset p-3">
              <div
                aria-hidden
                className="pointer-events-none absolute inset-y-0 w-px bg-accent-500"
                style={{ left: `${percent(currentTime, safeDuration)}%` }}
              />

              <LaneLabel label="Speaker turns" count={turns.length} />
              {turnLanes.length === 0 ? (
                <p className="text-xs text-fg-muted">No speaker turns yet.</p>
              ) : (
                turnLanes.map((lane, index) => (
                  <div key={lane.cluster} className="relative h-7">
                    <span className="absolute -top-4 left-0 truncate text-[10px] uppercase tracking-wide text-fg-subtle">
                      {lane.cluster}
                    </span>
                    {lane.items.map((turn) => (
                      <button
                        key={turn.id}
                        type="button"
                        title={`${lane.cluster} · ${formatTime(turn.start_s)}–${formatTime(turn.end_s)}`}
                        aria-label={`${lane.cluster} from ${formatTime(turn.start_s)} to ${formatTime(turn.end_s)}`}
                        onClick={() => onSeek((turn.start_s + turn.end_s) / 2)}
                        className={cn(
                          'focus-ring absolute top-0 h-6 min-w-6 rounded-sm border text-[10px] text-fg transition-opacity hover:opacity-80',
                          TURN_TONES[index % TURN_TONES.length],
                        )}
                        style={blockStyle(turn.start_s, turn.end_s, safeDuration)}
                      >
                        {lane.cluster}
                      </button>
                    ))}
                  </div>
                ))
              )}

              <LaneLabel label="Face tracks" count={lanes.reduce((sum, lane) => sum + lane.items.length, 0)} />
              {lanes.length === 0 ? (
                <p className="text-xs text-fg-muted">
                  No face tracks for the selected angle.
                </p>
              ) : (
                lanes.map((lane, index) => (
                  <div key={lane.cluster} className="relative h-7">
                    <span className="absolute -top-4 left-0 truncate text-[10px] uppercase tracking-wide text-fg-subtle">
                      {lane.cluster}
                    </span>
                    {lane.items.map((track) => (
                      <button
                        key={track.id}
                        type="button"
                        title={`${lane.cluster} · ${formatTime(track.start_s)}–${formatTime(track.end_s)} · ${Math.round(track.quality * 100)}%`}
                        aria-label={`${lane.cluster} face from ${formatTime(track.start_s)} to ${formatTime(track.end_s)}`}
                        onClick={() => onSeek((track.start_s + track.end_s) / 2)}
                        className={cn(
                          'focus-ring absolute top-0 h-6 min-w-6 rounded-sm border text-[10px] text-fg transition-opacity hover:opacity-80',
                          TRACK_TONES[index % TRACK_TONES.length],
                        )}
                        style={blockStyle(track.start_s, track.end_s, safeDuration)}
                      >
                        {lane.cluster}
                      </button>
                    ))}
                  </div>
                ))
              )}
            </div>

            <div
              role="progressbar"
              aria-label="Playback position"
              aria-valuemin={0}
              aria-valuemax={Math.round(safeDuration)}
              aria-valuenow={Math.round(safeTime)}
              aria-valuetext={`${formatTime(safeTime)} of ${formatTime(safeDuration)}`}
              className="relative h-1.5 overflow-hidden rounded-full bg-bg-muted"
            >
              <div
                className="h-full rounded-full bg-accent-500"
                style={{ width: `${percent(safeTime, safeDuration)}%` }}
              />
            </div>
          </div>
        )}
      </CardBody>
    </Card>
  );
}

interface Lane<T> {
  cluster: string;
  items: T[];
}

function groupByCluster<T extends { cluster: string; start_s: number }>(
  items: T[],
): Lane<T>[] {
  const lanes = new Map<string, T[]>();
  for (const item of items) {
    const bucket = lanes.get(item.cluster) ?? [];
    bucket.push(item);
    lanes.set(item.cluster, bucket);
  }
  return [...lanes.entries()]
    .map(([cluster, entries]) => ({
      cluster,
      items: entries.sort((left, right) => left.start_s - right.start_s),
    }))
    .sort((left, right) => left.cluster.localeCompare(right.cluster));
}

function LaneLabel({ label, count }: { label: string; count: number }) {
  return (
    <div className="flex items-center justify-between pt-1 text-xs font-medium text-fg-muted">
      <span>{label}</span>
      <span>{count}</span>
    </div>
  );
}

function blockStyle(start: number, end: number, duration: number) {
  const left = Math.max(0, Math.min(100, (start / duration) * 100));
  const width = Math.max(0.4, Math.min(100 - left, ((end - start) / duration) * 100));
  return { left: `${left}%`, width: `${width}%` };
}

function percent(value: number, duration: number): number {
  if (duration <= 0) return 0;
  return Math.max(0, Math.min(100, (value / duration) * 100));
}

function formatTime(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const remainder = total % 60;
  return `${minutes}:${String(remainder).padStart(2, '0')}`;
}
