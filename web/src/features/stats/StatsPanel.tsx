import { useQueries, useQuery } from "@tanstack/react-query";
import { Badge, Card, CardBody, CardHeader, EmptyState, Loading } from "@ui";
import { BarChart3 } from "lucide-react";
import { lazy, Suspense } from "react";
import { api } from "../../api/client";
import { formatTimestamp } from "../../api/format";
import { QUERY_KEYS } from "../../api/query-keys";
import type {
  CoverageStats,
  EpisodeStats,
  PairOverlap,
  PersonStats,
  RollupStats,
  Season,
} from "../../api/types";

// Wrapped is its own lazy slice inside the stats panels: the episode/show
// stats tables render without waiting for the larger animated Wrapped UI.
const WrappedStats = lazy(() =>
  import("./wrapped/WrappedStats").then((module) => ({ default: module.WrappedStats })),
);

/** Seconds as a timestamp (0 renders 0:00, never a blank). */
function fmtSeconds(value: number): string {
  return formatTimestamp(value);
}

function fmtPct(value: number): string {
  return `${value.toFixed(1)}%`;
}

function ShareBar({ pct }: { pct: number }) {
  const width = Math.min(100, Math.max(0, pct));
  return (
    <div className="mt-1 h-1.5 w-full min-w-24 rounded bg-bg-muted" aria-hidden="true">
      <div className="h-full rounded bg-accent-500" style={{ width: `${width}%` }} />
    </div>
  );
}

function auditBadge(person: PersonStats) {
  const reason = person.audit?.reason;
  if (reason === "lost") return <Badge variant="danger">Lost</Badge>;
  if (reason === "low_activity") return <Badge variant="warning">Low activity</Badge>;
  if (reason === "no_speech") return <Badge variant="neutral">No speech</Badge>;
  return null;
}

function clearanceBadges(person: PersonStats) {
  return (
    <>
      {person.cleared === true ? <Badge variant="neutral">Cleared</Badge> : null}
      {person.cleared === false ? (
        <>
          <Badge variant="warning">Not cleared</Badge>{" "}
          <span className="text-xs text-fg-muted">
            {(person.clearance_missing ?? []).join(", ")}
          </span>
        </>
      ) : null}
    </>
  );
}

function speakingCell(person: PersonStats) {
  return (
    <>
      {fmtSeconds(person.speaking_s)} · {fmtPct(person.speaking_share_pct)}
    </>
  );
}

function turnsCell(person: PersonStats) {
  return (
    <>
      {person.turn_count}
      <span className="block text-xs text-fg-muted">
        longest {fmtSeconds(person.longest_monologue_s)}
      </span>
    </>
  );
}

function wordsCell(person: PersonStats, maxWords: number) {
  return (
    <>
      {person.words.toLocaleString()}
      <span className="block text-xs text-fg-muted">{Math.round(person.words_per_minute)}/min</span>
      <ShareBar pct={(person.words / maxWords) * 100} />
    </>
  );
}

function screenCell(person: PersonStats) {
  return (
    <>
      {fmtSeconds(person.screen_s)} · {fmtPct(person.screen_pct_runtime)}
      <ShareBar pct={person.screen_pct_runtime} />
      <span className="block text-xs text-fg-muted">
        speaking while visible {fmtPct(person.speaking_visible_share_pct)}
      </span>
    </>
  );
}

function interruptionsCell(person: PersonStats) {
  return (
    <>
      {person.interruptions}
      <span className="block text-xs text-fg-muted">
        of {person.interruption_attempts} attempts ·{" "}
        {fmtPct(person.successful_interruption_rate * 100)}
      </span>
      <span className="block text-xs text-fg-muted">
        Per victim pair · bleed-inflated upper bound — compare Words/min
      </span>
    </>
  );
}

function PersonStatsTable({
  persons,
  showAppearances = false,
}: {
  persons: PersonStats[];
  showAppearances?: boolean;
}) {
  const maxWords = Math.max(1, ...persons.map((person) => person.words));
  return (
    <>
      <ul className="divide-y divide-border md:hidden">
        {persons.map((person) => (
          <li key={person.person_id} className="min-w-0 space-y-2 px-3 py-3">
            <p className="flex flex-wrap items-center gap-2">
              <span className="font-medium text-fg">{person.person_name}</span> {auditBadge(person)}
              {clearanceBadges(person)}
            </p>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-3 text-sm">
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Speaking
                </dt>
                <dd className="text-fg">{speakingCell(person)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">Turns</dt>
                <dd className="text-fg">{turnsCell(person)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Median turn
                </dt>
                <dd className="text-fg">{fmtSeconds(person.median_turn_s)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">Words</dt>
                <dd className="text-fg">{wordsCell(person, maxWords)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Screen
                </dt>
                <dd className="text-fg">{screenCell(person)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Interruptions
                </dt>
                <dd className="text-fg">{interruptionsCell(person)}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Backchannels
                </dt>
                <dd className="text-fg">{person.backchannels}</dd>
              </div>
              {showAppearances ? (
                <div className="min-w-0">
                  <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                    Episodes
                  </dt>
                  <dd className="text-fg">
                    {person.appearances_speaking} speaking · {person.appearances_visible} visible
                  </dd>
                </div>
              ) : null}
            </dl>
          </li>
        ))}
      </ul>
      <div className="hidden overflow-x-auto md:block">
        <table className="w-full text-sm">
          <thead>
            <tr>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Person
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Speaking
                <span className="block font-normal normal-case tracking-normal">
                  share of attributed speaking (unions overlap) — compare Words/min
                </span>
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Turns
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Median turn
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Words
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Screen
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Interruptions
              </th>
              <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                Backchannels
              </th>
              {showAppearances ? (
                <th className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-fg-muted">
                  Episodes
                </th>
              ) : null}
            </tr>
          </thead>
          <tbody>
            {persons.map((person) => (
              <tr key={person.person_id}>
                <td className="border-t border-border px-3 py-2">
                  <span className="font-medium text-fg">{person.person_name}</span>{" "}
                  {auditBadge(person)}
                  {clearanceBadges(person)}
                </td>
                <td className="border-t border-border px-3 py-2 text-fg">{speakingCell(person)}</td>
                <td className="border-t border-border px-3 py-2 text-fg">{turnsCell(person)}</td>
                <td className="border-t border-border px-3 py-2 text-fg">
                  {fmtSeconds(person.median_turn_s)}
                </td>
                <td className="border-t border-border px-3 py-2 text-fg">
                  {wordsCell(person, maxWords)}
                </td>
                <td className="border-t border-border px-3 py-2 text-fg">{screenCell(person)}</td>
                <td className="border-t border-border px-3 py-2 text-fg">
                  {interruptionsCell(person)}
                </td>
                <td className="border-t border-border px-3 py-2 text-fg">{person.backchannels}</td>
                {showAppearances ? (
                  <td className="border-t border-border px-3 py-2 text-fg">
                    {person.appearances_speaking} speaking · {person.appearances_visible} visible
                  </td>
                ) : null}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

interface UnorderedPair {
  first: string;
  second: string;
  seconds: number;
  events: number;
}

function unorderedPairs(pairwise: PairOverlap[]): UnorderedPair[] {
  const byKey = new Map<string, UnorderedPair>();
  for (const row of pairwise) {
    const names = [row.person_name, row.other_person_name].sort();
    const key = names.join("|");
    const existing = byKey.get(key);
    if (existing) {
      existing.events += row.events;
    } else {
      byKey.set(key, {
        first: names[0] ?? row.person_name,
        second: names[1] ?? row.other_person_name,
        seconds: row.overlap_s,
        events: row.events,
      });
    }
  }
  return [...byKey.values()].sort((a, b) => b.seconds - a.seconds);
}

function CoverageLine({ coverage }: { coverage: CoverageStats }) {
  const confidence =
    coverage.mean_speaker_confidence == null ? null : coverage.mean_speaker_confidence.toFixed(2);
  return (
    <div className="space-y-1">
      <p className="text-sm text-fg-muted">
        Coverage: {fmtPct(coverage.segments_attributed_pct)} of segments attributed ·{" "}
        {fmtPct(coverage.segment_duration_attributed_pct)} of speaking duration ·{" "}
        {fmtSeconds(coverage.unattributed_s)} unattributed · ASD scored (chunked){" "}
        {fmtPct(coverage.asd_scored_share_pct)} · unassigned face clusters{" "}
        {coverage.unassigned_face_clusters}
        {confidence ? ` · mean segment confidence ${confidence}` : ""}
      </p>
      <p className="text-xs text-fg-muted">
        Speaking, overlap and interruption counts come from mic-VAD unions — lav bleed inflates
        them. Words and response latency use the attributed transcript floor.
      </p>
    </div>
  );
}

function SummaryStrip({ items }: { items: Array<{ label: string; value: string }> }) {
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3">
      {items.map((item) => (
        <div key={item.label}>
          <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
            {item.label}
          </dt>
          <dd className="text-sm text-fg">{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

function latencyText(stats: EpisodeStats | RollupStats): string {
  const value = stats.median_response_latency_s;
  if (value == null) return "Not measured";
  // Sub-second medians are the signal here; a floored timestamp would
  // render a typical 0.72 s response as 0:00.
  return value < 60 ? `${value.toFixed(2)} s` : fmtSeconds(value);
}

/**
 * Episode statistics: per-person speaking/screen table with bars, the
 * talk-over pairs and a coverage line. Fetches independently of the rest
 * of the episode page so a stats failure never blocks playback.
 */
export function EpisodeStatsPanel({ episodeId }: { episodeId: string }) {
  const statsQuery = useQuery({
    queryKey: QUERY_KEYS.episodes.stats(episodeId),
    queryFn: ({ signal }) => api.getEpisodeStats(episodeId, signal),
    enabled: Boolean(episodeId),
  });
  const stats: EpisodeStats | null = statsQuery.data ?? null;
  const failed = statsQuery.isError;

  const pairs = stats ? unorderedPairs(stats.pairwise) : [];

  return (
    <section aria-label="Statistics">
      <Card variant="bordered" padding="none">
        <CardHeader title="Statistics" />
        <CardBody>
          {failed ? (
            <p role="alert" className="text-sm text-danger-700">
              Statistics unavailable for this episode.
            </p>
          ) : !stats ? (
            <Loading label="Loading statistics…" />
          ) : (
            <div className="space-y-4">
              <Suspense fallback={<Loading label="Loading wrapped summary…" />}>
                <WrappedStats stats={stats} scopeLabel="This episode" />
              </Suspense>
              <SummaryStrip
                items={[
                  { label: "Runtime", value: fmtSeconds(stats.runtime_s) },
                  { label: "Cast", value: `${stats.cast_size}` },
                  {
                    label: "Silence",
                    value: `${fmtSeconds(stats.silence_s)} · ${fmtPct(stats.silence_ratio * 100)}`,
                  },
                  {
                    label: "Overlapped · raw unions",
                    value: `${fmtSeconds(stats.overlapped_s)} · ${fmtPct(stats.overlapped_pct_runtime)}`,
                  },
                  {
                    label: "Median response",
                    value: latencyText(stats),
                  },
                  { label: "Longest pause", value: fmtSeconds(stats.longest_pause_s) },
                ]}
              />
              {stats.persons.length === 0 ? (
                <EmptyState
                  title="No attributed speech yet"
                  description="Diarize the episode and run speaker resolution, then statistics appear here with per-person speaking time, words and screen time."
                  icon={<BarChart3 size={28} />}
                />
              ) : (
                <>
                  <PersonStatsTable persons={stats.persons} />
                  <div>
                    <h3 className="text-sm font-semibold text-fg">Talk-over pairs</h3>
                    <p className="text-xs text-fg-muted">
                      Seconds on raw unions · events on gap-joined segments · bleed-inflated upper
                      bound
                    </p>
                    {pairs.length === 0 ? (
                      <p className="mt-1 text-sm text-fg-muted">No counted overlap events.</p>
                    ) : (
                      <ul className="mt-1 space-y-1">
                        {pairs.map((pair) => (
                          <li key={`${pair.first}|${pair.second}`} className="text-sm text-fg">
                            {pair.first} × {pair.second}: {fmtSeconds(pair.seconds)} overlapped ·{" "}
                            {pair.events} talk-over events
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </>
              )}
              <CoverageLine coverage={stats.coverage} />
            </div>
          )}
        </CardBody>
      </Card>
    </section>
  );
}

function RollupSection({
  title,
  stats,
  failed,
}: {
  title: string;
  stats: RollupStats | null;
  failed: boolean;
}) {
  return (
    <Card variant="bordered" padding="none">
      <CardHeader title={title} />
      <CardBody>
        {failed ? (
          <p role="alert" className="text-sm text-danger-700">
            Statistics unavailable.
          </p>
        ) : !stats ? (
          <Loading label="Loading statistics…" />
        ) : (
          <div className="space-y-4">
            <SummaryStrip
              items={[
                { label: "Episodes", value: `${stats.episode_count}` },
                { label: "Runtime", value: fmtSeconds(stats.runtime_s) },
                {
                  label: "Cast per episode",
                  value:
                    stats.cast_sizes.length > 0
                      ? `${stats.cast_sizes.join(", ")} (mean ${stats.cast_size_mean.toFixed(1)})`
                      : "0",
                },
                {
                  label: "Silence",
                  value: `${fmtSeconds(stats.silence_s)} · ${fmtPct(stats.silence_ratio * 100)}`,
                },
                {
                  label: "Overlapped · raw unions",
                  value: `${fmtSeconds(stats.overlapped_s)} · ${fmtPct(stats.overlapped_pct_runtime)}`,
                },
                { label: "Median response", value: latencyText(stats) },
              ]}
            />
            {stats.persons.length === 0 ? (
              <EmptyState
                title="No attributed speech yet"
                description="These episodes have no resolved, attributed speech yet, so per-person totals are zero."
                icon={<BarChart3 size={28} />}
              />
            ) : (
              <PersonStatsTable persons={stats.persons} showAppearances />
            )}
            <CoverageLine coverage={stats.coverage} />
          </div>
        )}
      </CardBody>
    </Card>
  );
}

/**
 * Show and season statistics rollups for the show page Stats tab.
 * Shares are recomputed by the API from pooled totals.
 */
export function ShowStatsPanel({ showId, seasons }: { showId: string; seasons: Season[] }) {
  const showStatsQuery = useQuery({
    queryKey: QUERY_KEYS.shows.stats(showId),
    queryFn: ({ signal }) => api.getShowStats(showId, signal),
    enabled: Boolean(showId),
  });
  const showStats: RollupStats | null = showStatsQuery.data ?? null;
  const showFailed = showStatsQuery.isError;
  const seasonQueries = useQueries({
    queries: seasons.map((season) => ({
      queryKey: QUERY_KEYS.shows.seasonStats(showId, season.id),
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        api.getSeasonStats(showId, season.id, signal),
      enabled: Boolean(showId),
    })),
  });
  const seasonStats: Record<string, RollupStats> = {};
  const seasonFailed: Record<string, boolean> = {};
  seasons.forEach((season, index) => {
    const q = seasonQueries[index];
    if (q?.data) seasonStats[season.id] = q.data;
    if (q?.isError) seasonFailed[season.id] = true;
  });

  return (
    <div className="space-y-4">
      {showStats ? (
        <Suspense fallback={<Loading label="Loading wrapped summary…" />}>
          <WrappedStats stats={showStats} scopeLabel="The whole show" showId={showId} />
        </Suspense>
      ) : null}
      <RollupSection title="Show statistics" stats={showStats} failed={showFailed} />
      {seasons.map((season) => (
        <RollupSection
          key={season.id}
          title={`${season.name} statistics`}
          stats={seasonStats[season.id] ?? null}
          failed={Boolean(seasonFailed[season.id])}
        />
      ))}
    </div>
  );
}
