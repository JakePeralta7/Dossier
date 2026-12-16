import { useQueries, useQuery } from "@tanstack/react-query";
import { Button, Card, CardBody, CardHeader, CopyButton } from "@ui";
import { ChevronLeft, ChevronRight, Trophy, Users } from "lucide-react";
import type { KeyboardEvent, ReactNode } from "react";
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../../api/client";
import { QUERY_KEYS } from "../../../api/query-keys";
import type { EpisodeStats, PersonStats, RollupStats } from "../../../api/types";
import {
  resolveWidgetSlots,
  type WidgetA11yContract,
  type WidgetSlot,
} from "../../../core/registry";
import {
  buildSummaryText,
  computeSuperlatives,
  formatHumanDuration,
  formatPct,
  OVERLAP_CAVEAT,
  type Superlative,
  unorderedPairs,
  winnerNames,
} from "./wrapped-utils";
import "./wrapped.css";

/** True when the OS asks for calm: no count-up, no smooth scrolling. */
function useReducedMotion(): boolean {
  const [reduced] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  return reduced;
}

/**
 * Animated numeral: rAF-eased count-up to the final value. Screen readers
 * get the settled value from a visually hidden span; the moving copy is
 * aria-hidden so announcements don't stutter. Reduced-motion users see the
 * final value immediately.
 */
function CountUp({
  value,
  format,
  className,
}: {
  value: number;
  format: (n: number) => string;
  className?: string;
}) {
  const reduced = useReducedMotion();
  const [display, setDisplay] = useState(() => (reduced ? value : 0));

  useEffect(() => {
    if (reduced) {
      setDisplay(value);
      return;
    }
    let raf = 0;
    const durationMs = 900;
    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const inv = 1 - progress;
      const eased = 1 - inv * inv * inv;
      setDisplay(value * eased);
      if (progress < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, reduced]);

  return (
    <span className={className}>
      <span aria-hidden="true">{format(display)}</span>
      <span className="sr-only">{format(value)}</span>
    </span>
  );
}

function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part.charAt(0).toUpperCase())
    .join("");
}

interface WrappedStep {
  id: string;
  label: string;
}

const ZERO_COPY: Record<string, string> = {
  backchannel: "Not one encouraging hum — stoic to the end.",
  interruptions: "Polite to a fault: nobody talked over anybody (that we counted).",
};

function SuperlativeTile({ entry }: { entry: Superlative }) {
  const tied = entry.winners.length > 1;
  return (
    <div className="rounded-lg border border-border bg-bg-surface p-4">
      <p className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-fg-muted">
        <Trophy size={14} aria-hidden="true" className="text-accent-600" />
        {entry.label}
      </p>
      {entry.isZero ? (
        <>
          <p className="mt-2 font-semibold text-fg">Nobody</p>
          <p className="mt-1 text-sm text-fg-muted">{ZERO_COPY[entry.key] ?? "No data yet."}</p>
        </>
      ) : (
        <>
          <p className="mt-2 font-semibold text-fg">{winnerNames(entry.winners)}</p>
          <p className="mt-1 text-2xl font-bold text-accent-600">{entry.valueText}</p>
          {tied ? <p className="mt-1 text-xs text-fg-muted">Tied — great minds.</p> : null}
        </>
      )}
    </div>
  );
}

function CastRow({ person, rank }: { person: PersonStats; rank: number }) {
  const share = Math.min(100, Math.max(0, person.speaking_share_pct));
  return (
    <li className="flex items-start gap-3">
      <span
        aria-hidden="true"
        className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-accent-50 font-semibold text-accent-700"
      >
        {initials(person.person_name)}
      </span>
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-baseline gap-x-2">
          <span className="font-medium text-fg">{person.person_name}</span>
          <span className="text-sm text-fg-muted">
            {formatHumanDuration(person.speaking_s)} speaking ·{" "}
            {formatPct(person.speaking_share_pct)} of all speaking
          </span>
        </p>
        <div
          role="progressbar"
          aria-label={`${person.person_name} speaking share`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(share)}
          aria-valuetext={`${formatPct(person.speaking_share_pct)} of attributed speaking`}
          className="mt-1.5 h-2.5 w-full rounded-full bg-bg-muted"
        >
          <div
            className="wrapped-bar-fill h-full rounded-full bg-accent-500"
            style={{ width: `${share}%`, opacity: Math.max(0.45, 1 - rank * 0.09) }}
          />
        </div>
        <p className="mt-1 text-xs text-fg-muted">
          {person.turn_count} turns · {person.words.toLocaleString()} words ·{" "}
          {Math.round(person.words_per_minute)}/min · longest run{" "}
          {formatHumanDuration(person.longest_monologue_s)}
        </p>
      </div>
    </li>
  );
}

interface EpisodeFaceOffRow {
  id: string;
  title: string;
  runtimeS: number;
  speechS: number;
  silenceS: number;
}

/** Per-episode stats for the face-off step, via the existing query keys. */
function useEpisodeFaceOff(showId: string | undefined): {
  rows: EpisodeFaceOffRow[];
  loading: boolean;
  failedCount: number;
  /** The episode list itself failed (distinct from per-episode stats failures). */
  listFailed: boolean;
  /** Total episodes on the show per the list response, when known. */
  totalEpisodes: number | undefined;
  /** Episodes actually loaded into the face-off (capped at the page size). */
  loadedCount: number;
} {
  const episodesQuery = useQuery({
    queryKey: QUERY_KEYS.shows.episodes(showId ?? ""),
    queryFn: ({ signal }) => api.listEpisodes(showId as string, 100, 0, signal),
    enabled: Boolean(showId),
  });
  const episodes = episodesQuery.data?.items ?? [];
  const statsQueries = useQueries({
    queries: episodes.map((episode) => ({
      queryKey: QUERY_KEYS.episodes.stats(episode.id),
      queryFn: ({ signal }: { signal: AbortSignal }) => api.getEpisodeStats(episode.id, signal),
      enabled: Boolean(showId),
    })),
  });
  const rows: EpisodeFaceOffRow[] = [];
  let failedCount = 0;
  episodes.forEach((episode, index) => {
    const q = statsQueries[index];
    if (q?.data) {
      rows.push({
        id: episode.id,
        title: episode.title,
        runtimeS: q.data.runtime_s,
        speechS: q.data.speech_s,
        silenceS: q.data.silence_s,
      });
    } else if (q?.isError) {
      failedCount += 1;
    }
  });
  return {
    rows,
    loading: episodesQuery.isPending || statsQueries.some((q) => q.isPending),
    failedCount,
    listFailed: episodesQuery.isError,
    totalEpisodes: episodesQuery.data?.total,
    loadedCount: episodes.length,
  };
}

function FaceOffRowView({ row }: { row: EpisodeFaceOffRow }) {
  const runtime = Math.max(1, row.runtimeS);
  const speechPct = Math.min(100, (row.speechS / runtime) * 100);
  const silencePct = Math.min(100, (row.silenceS / runtime) * 100);
  return (
    <li>
      <p className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
        <span className="min-w-0 font-medium text-fg">{row.title}</span>
        <span className="text-fg-muted">
          {formatHumanDuration(row.runtimeS)} · speaking {formatHumanDuration(row.speechS)} ·
          silence {formatHumanDuration(row.silenceS)}
        </span>
      </p>
      <div className="mt-1.5 space-y-1">
        <div
          role="progressbar"
          aria-label={`${row.title} speaking share of runtime`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(speechPct)}
          aria-valuetext={`speaking ${formatHumanDuration(row.speechS)} of ${formatHumanDuration(row.runtimeS)} runtime`}
          className="h-2 w-full rounded-full bg-bg-muted"
        >
          <div
            className="wrapped-bar-fill h-full rounded-full bg-accent-500"
            style={{ width: `${speechPct}%` }}
          />
        </div>
        <div
          role="progressbar"
          aria-label={`${row.title} silence share of runtime`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(silencePct)}
          aria-valuetext={`silence ${formatHumanDuration(row.silenceS)} of ${formatHumanDuration(row.runtimeS)} runtime`}
          className="h-2 w-full rounded-full bg-accent-100"
        >
          <div
            className="wrapped-bar-fill h-full rounded-full bg-fg-muted"
            style={{ width: `${silencePct}%` }}
          />
        </div>
      </div>
    </li>
  );
}

/** Presence-only context used to derive which Wrapped steps and sections exist. */
export interface WrappedSectionPresence {
  hasPersons: boolean;
  showId?: string;
}

/** Render context shared by the Wrapped section registry (read-only views of the page stats). */
export interface WrappedSectionRenderContext {
  stats: EpisodeStats | RollupStats;
  scopeLabel: string;
  showId?: string;
  persons: PersonStats[];
  sortedPersons: PersonStats[];
  superlatives: Superlative[];
  pairs: ReturnType<typeof unorderedPairs>;
  totalWords: number;
  spokeCount: number;
  everyoneSpoke: boolean;
  summaryText: string;
  heroStats: Array<{ label: string; node: ReactNode }>;
  talkative: Superlative | undefined;
  episodeCount: number | undefined;
  sectionRing: (id: string) => string;
  setSectionRef: (id: string) => (node: HTMLElement | null) => void;
}

/** Declared Wrapped section slot: stepper steps derive from these labels. */
export interface WrappedSectionSlot extends WidgetSlot<WrappedSectionPresence> {
  render: (context: WrappedSectionRenderContext) => ReactNode;
}

const WRAPPED_SECTION_A11Y: WidgetA11yContract = {
  headingLevel: 3,
  keyboard: ["wrapped-stepper"],
  motion: "respects-reduced-motion",
  liveRegion: "none",
};

/**
 * The Wrapped section registry. Steps, segment buttons and the full scrollable
 * stack all derive from this one ordered list; each section owns its heading,
 * progressbar aria and reduced-motion treatment. Face-off is show-scope only
 * and its async queries live inside its own body component.
 */
export const WRAPPED_SECTION_SLOTS: readonly WrappedSectionSlot[] = [
  {
    id: "hero",
    label: "The headline",
    order: 10,
    a11y: WRAPPED_SECTION_A11Y,
    render: (ctx) => {
      const {
        stats,
        scopeLabel,
        persons,
        spokeCount,
        everyoneSpoke,
        totalWords,
        talkative,
        heroStats,
        sectionRing,
        setSectionRef,
      } = ctx;
      return (
        <section
          id="wrapped-hero"
          aria-labelledby="wrapped-hero-title"
          ref={setSectionRef("hero")}
          className={sectionRing("hero")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter bg-accent-50">
            <CardBody>
              <p className="text-xs font-semibold uppercase tracking-widest text-accent-700">
                Wrapped · {scopeLabel}
              </p>
              <h3 id="wrapped-hero-title" className="sr-only">
                The headline
              </h3>
              <p className="mt-2 text-5xl font-bold leading-none text-fg sm:text-6xl">
                <CountUp
                  value={stats.runtime_s}
                  format={formatHumanDuration}
                  className="wrapped-hero-num"
                />
              </p>
              <p className="mt-2 text-lg text-fg">of recorded time, start to finish</p>
              <p className="mt-3 max-w-prose text-sm text-fg">
                {everyoneSpoke
                  ? "Every single person got a moment on the mic — a full-house performance."
                  : spokeCount > 0
                    ? `${spokeCount} of ${persons.length} attributed voices actually spoke.`
                    : "No attributed speech yet — diarize and resolve speakers to unwrap the voices."}{" "}
                …with {formatHumanDuration(stats.silence_s)} of comfortable silence in the mix (
                {formatPct(stats.silence_ratio * 100)}). Even the pauses were on beat.
              </p>
              <p className="mt-4 flex flex-wrap items-center gap-x-2 text-sm text-fg-muted">
                <Users size={16} aria-hidden="true" className="text-accent-600" />
                <span>
                  {totalWords > 0 ? (
                    <>
                      <CountUp value={totalWords} format={(n) => Math.round(n).toLocaleString()} />{" "}
                      words said out loud
                      {talkative && !talkative.isZero && talkative.winners.length > 0
                        ? `, led by ${winnerNames(talkative.winners)}`
                        : ""}
                      .
                    </>
                  ) : (
                    "Words will appear here once a transcript is attributed."
                  )}
                </span>
              </p>
              <dl className="mt-4 grid grid-cols-3 gap-3">
                {heroStats.map((item) => (
                  <div key={item.label} className="min-w-0">
                    <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                      {item.label}
                    </dt>
                    <dd className="truncate text-base font-semibold text-fg">{item.node}</dd>
                  </div>
                ))}
              </dl>
            </CardBody>
          </Card>
        </section>
      );
    },
  },
  {
    id: "cast",
    label: "The cast",
    order: 20,
    when: (presence) => presence.hasPersons,
    a11y: WRAPPED_SECTION_A11Y,
    render: (ctx) => {
      const { sortedPersons, sectionRing, setSectionRef } = ctx;
      return (
        <section
          id="wrapped-cast"
          aria-labelledby="wrapped-cast-title"
          ref={setSectionRef("cast")}
          className={sectionRing("cast")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter">
            <CardHeader title="The cast" description="Who held the floor, and for how long." />
            <CardBody>
              <h3 id="wrapped-cast-title" className="sr-only">
                The cast
              </h3>
              <ul className="space-y-4">
                {sortedPersons.map((person, rank) => (
                  <CastRow key={person.person_id} person={person} rank={rank} />
                ))}
              </ul>
              <p className="mt-3 text-xs text-fg-muted">
                Share is of attributed speaking seconds (people&apos;s unions can overlap under mic
                bleed) — compare words/min for pace.
              </p>
            </CardBody>
          </Card>
        </section>
      );
    },
  },
  {
    id: "superlatives",
    label: "Superlatives",
    order: 30,
    when: (presence) => presence.hasPersons,
    a11y: WRAPPED_SECTION_A11Y,
    render: (ctx) => {
      const { superlatives, sectionRing, setSectionRef } = ctx;
      return (
        <section
          id="wrapped-superlatives"
          aria-labelledby="wrapped-superlatives-title"
          ref={setSectionRef("superlatives")}
          className={sectionRing("superlatives")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter">
            <CardHeader title="Superlatives" description="The unofficial awards ceremony." />
            <CardBody>
              <h3 id="wrapped-superlatives-title" className="sr-only">
                Superlatives
              </h3>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {superlatives.map((entry) => (
                  <SuperlativeTile key={entry.key} entry={entry} />
                ))}
              </div>
              <p className="mt-3 text-xs text-fg-muted">
                Interruptions are counted per victim pair and inflated by mic bleed — a ceiling, not
                a court transcript.
              </p>
            </CardBody>
          </Card>
        </section>
      );
    },
  },
  {
    id: "overlap",
    label: "Overlap meter",
    order: 40,
    a11y: WRAPPED_SECTION_A11Y,
    render: (ctx) => {
      const { stats, pairs, sectionRing, setSectionRef } = ctx;
      return (
        <section
          id="wrapped-overlap"
          aria-labelledby="wrapped-overlap-title"
          ref={setSectionRef("overlap")}
          className={sectionRing("overlap")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter">
            <CardHeader
              title="Overlap meter"
              description="How much of the time, more than one voice at once."
            />
            <CardBody>
              <h3 id="wrapped-overlap-title" className="sr-only">
                Overlap meter
              </h3>
              <p className="text-4xl font-bold text-fg">
                <CountUp value={stats.overlapped_pct_runtime} format={formatPct} />
              </p>
              <div
                role="progressbar"
                aria-label="Overlapped share of runtime"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(Math.min(100, stats.overlapped_pct_runtime))}
                aria-valuetext={`${formatPct(stats.overlapped_pct_runtime)} of runtime overlapped`}
                className="mt-3 h-3 w-full rounded-full bg-bg-muted"
              >
                <div
                  className="wrapped-bar-fill h-full rounded-full bg-accent-500"
                  style={{ width: `${Math.min(100, Math.max(0, stats.overlapped_pct_runtime))}%` }}
                />
              </div>
              <p className="mt-2 text-sm text-fg">
                {formatHumanDuration(stats.overlapped_s)} overlapped out of{" "}
                {formatHumanDuration(stats.runtime_s)} of runtime.
              </p>
              {pairs.length > 0 ? (
                <ul className="mt-3 space-y-1 text-sm text-fg">
                  {pairs.map((pair) => (
                    <li key={`${pair.first}|${pair.second}`}>
                      <span className="font-medium">
                        {pair.first} × {pair.second}
                      </span>
                      {" — "}
                      {formatHumanDuration(pair.seconds)} talking over each other · {pair.events}{" "}
                      talk-over events
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-3 text-sm text-fg-muted">
                  No counted overlap — everyone politely waited their turn.
                </p>
              )}
              <p className="mt-3 text-xs text-fg-muted">{OVERLAP_CAVEAT}</p>
            </CardBody>
          </Card>
        </section>
      );
    },
  },
  {
    id: "faceoff",
    label: "Episode face-off",
    order: 50,
    when: (presence) => Boolean(presence.showId),
    a11y: { ...WRAPPED_SECTION_A11Y, liveRegion: "assertive" },
    render: (ctx) => {
      const { showId, sectionRing, setSectionRef } = ctx;
      if (!showId) return null;
      return (
        <section
          id="wrapped-faceoff"
          aria-labelledby="wrapped-faceoff-title"
          ref={setSectionRef("faceoff")}
          className={sectionRing("faceoff")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter">
            <CardHeader
              title="Episode face-off"
              description="Runtime, speaking and silence, episode by episode."
            />
            <CardBody>
              <h3 id="wrapped-faceoff-title" className="sr-only">
                Episode face-off
              </h3>
              <FaceOffSectionBody showId={showId} />
            </CardBody>
          </Card>
        </section>
      );
    },
  },
  {
    id: "coverage",
    label: "Coverage & TL;DR",
    order: 60,
    a11y: WRAPPED_SECTION_A11Y,
    render: (ctx) => {
      const { stats, summaryText, sectionRing, setSectionRef } = ctx;
      return (
        <section
          id="wrapped-coverage"
          aria-labelledby="wrapped-coverage-title"
          ref={setSectionRef("coverage")}
          className={sectionRing("coverage")}
        >
          <Card variant="bordered" padding="none" className="wrapped-enter">
            <CardHeader
              title="Coverage & TL;DR"
              description="How much of this we can actually attribute."
            />
            <CardBody>
              <h3 id="wrapped-coverage-title" className="sr-only">
                Coverage and summary
              </h3>
              <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div>
                  <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                    Segments attributed
                  </dt>
                  <dd className="text-base font-semibold text-fg">
                    {formatPct(stats.coverage.segments_attributed_pct)}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                    Duration attributed
                  </dt>
                  <dd className="text-base font-semibold text-fg">
                    {formatPct(stats.coverage.segment_duration_attributed_pct)}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                    Unattributed
                  </dt>
                  <dd className="text-base font-semibold text-fg">
                    {formatHumanDuration(stats.coverage.unattributed_s)}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs font-medium uppercase tracking-wide text-fg-muted">
                    ASD scored
                  </dt>
                  <dd className="text-base font-semibold text-fg">
                    {formatPct(stats.coverage.asd_scored_share_pct)}
                  </dd>
                </div>
              </dl>
              <p className="mt-4 whitespace-pre-line rounded-lg bg-accent-50 p-4 text-sm leading-relaxed text-fg">
                {summaryText}
              </p>
              <div className="mt-3 flex flex-wrap items-center gap-3">
                <CopyButton value={summaryText} label="Copy summary" showLabel />
                <p className="text-xs text-fg-muted">{OVERLAP_CAVEAT}</p>
              </div>
            </CardBody>
          </Card>
        </section>
      );
    },
  },
];

/** Async-isolated face-off body: only this show-scope section fetches episode stats. */
function FaceOffSectionBody({ showId }: { showId: string }) {
  const faceOff = useEpisodeFaceOff(showId);
  return (
    <>
      {faceOff.loading && faceOff.rows.length === 0 ? (
        <p className="text-sm text-fg-muted">Loading episode stats…</p>
      ) : faceOff.rows.length === 0 && faceOff.listFailed ? (
        <p role="alert" className="text-sm text-danger-700">
          Episode list unavailable — the face-off could not be loaded. Reload the page to try again.
        </p>
      ) : faceOff.rows.length === 0 && faceOff.failedCount > 0 ? (
        <p role="alert" className="text-sm text-danger-700">
          Episode stats could not be loaded for {faceOff.failedCount} episode(s). Reload the page to
          try again.
        </p>
      ) : faceOff.rows.length === 0 ? (
        <p className="text-sm text-fg-muted">
          No episode-level stats yet — analyze an episode and the face-off appears here.
        </p>
      ) : (
        <>
          <ul className="space-y-4">
            {faceOff.rows.map((row) => (
              <FaceOffRowView key={row.id} row={row} />
            ))}
          </ul>
          <p className="mt-3 text-xs text-fg-muted">
            Dark bar: speaking. Pale bar: silence. Both read against each episode&apos;s own
            runtime.
            {faceOff.failedCount > 0
              ? ` ${faceOff.failedCount} episode(s) could not be loaded and are left out.`
              : ""}
            {faceOff.totalEpisodes != null && faceOff.totalEpisodes > faceOff.loadedCount
              ? ` Showing the first ${faceOff.loadedCount} of ${faceOff.totalEpisodes} episodes.`
              : ""}
          </p>
        </>
      )}
    </>
  );
}

export interface WrappedStatsProps {
  stats: EpisodeStats | RollupStats;
  scopeLabel: string;
  /** Show scope only: enables the Episode face-off step. */
  showId?: string;
}

/**
 * Spotify-Wrapped-style stats: a stepped story viewer (progress segments,
 * prev/next buttons, arrow keys, tap targets) over the same sections,
 * which also render in full as a normal scrollable stack below the
 * controls — no content is trapped behind the interaction. Umber only:
 * the single Dossier accent and its tints/neutrals carry every chart.
 */
export function WrappedStats({ stats, scopeLabel, showId }: WrappedStatsProps) {
  const reduced = useReducedMotion();
  const persons = stats.persons;
  const episodeCount = "episode_count" in stats ? stats.episode_count : undefined;

  const sortedPersons = [...persons].sort((a, b) => b.speaking_s - a.speaking_s);
  const superlatives = computeSuperlatives(persons);
  const pairs = unorderedPairs(stats.pairwise).slice(0, 3);
  const totalWords = persons.reduce((sum, p) => sum + p.words, 0);
  const spokeCount = persons.filter((p) => p.speaking_s > 0).length;
  const everyoneSpoke = persons.length > 1 && spokeCount === persons.length;
  const summaryText = buildSummaryText({
    scopeLabel,
    runtimeS: stats.runtime_s,
    speechS: stats.speech_s,
    silenceS: stats.silence_s,
    overlappedPctRuntime: stats.overlapped_pct_runtime,
    persons,
    coverage: stats.coverage,
    episodeCount,
  });

  const hasPersons = persons.length > 0;
  const presence = useMemo<WrappedSectionPresence>(
    () => ({ hasPersons, showId }),
    [hasPersons, showId],
  );
  const visibleSections = useMemo(
    () => resolveWidgetSlots(WRAPPED_SECTION_SLOTS, presence),
    [presence],
  );
  const steps = useMemo<WrappedStep[]>(
    () => visibleSections.map((section) => ({ id: section.id, label: section.label })),
    [visibleSections],
  );

  const [step, setStep] = useState(0);
  const activeStep = Math.min(step, steps.length - 1);
  const sectionRefs = useRef(new Map<string, HTMLElement | null>());
  const mountedRef = useRef(false);

  const goToStep = useCallback(
    (index: number) => {
      const clamped = Math.max(0, Math.min(steps.length - 1, index));
      setStep(clamped);
    },
    [steps],
  );

  // Scrolling follows control changes only, never the initial mount.
  useEffect(() => {
    if (!mountedRef.current) {
      mountedRef.current = true;
      return;
    }
    const id = steps[activeStep]?.id;
    if (id) {
      sectionRefs.current.get(id)?.scrollIntoView({
        behavior: reduced ? "auto" : "smooth",
        block: "start",
      });
    }
  }, [activeStep, reduced, steps]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    if (event.key === "ArrowRight") {
      event.preventDefault();
      goToStep(activeStep + 1);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      goToStep(activeStep - 1);
    }
  };

  const setSectionRef = (id: string) => (node: HTMLElement | null) => {
    sectionRefs.current.set(id, node);
  };

  const sectionRing = (id: string) =>
    steps[activeStep]?.id === id ? "rounded-xl ring-2 ring-accent-500 ring-offset-2" : "rounded-xl";

  const heroStats: Array<{ label: string; node: ReactNode }> = [
    {
      label: "Speaking",
      node: formatHumanDuration(stats.speech_s),
    },
    {
      label: "Silence",
      node: `${formatHumanDuration(stats.silence_s)} · ${formatPct(stats.silence_ratio * 100)}`,
    },
    ...(episodeCount != null
      ? [{ label: "Episodes", node: `${episodeCount}` }]
      : [{ label: "Cast", node: `${persons.length}` }]),
  ];

  const talkative = superlatives[0];
  const sectionRenderContext: WrappedSectionRenderContext = {
    stats,
    scopeLabel,
    showId,
    persons,
    sortedPersons,
    superlatives,
    pairs,
    totalWords,
    spokeCount,
    everyoneSpoke,
    summaryText,
    heroStats,
    talkative,
    episodeCount,
    sectionRing,
    setSectionRef,
  };

  return (
    <section
      aria-label={`Wrapped stats for ${scopeLabel}. Step through the sections with the Back and Next buttons, the section buttons, or the arrow keys while the controls are focused; every section is also written out below in order.`}
    >
      <div
        role="toolbar"
        aria-label="Wrapped section controls"
        aria-orientation="horizontal"
        className="mb-4 space-y-3"
        onKeyDown={onKeyDown}
      >
        <nav aria-label="Wrapped sections" className="flex items-center gap-1.5">
          {steps.map((s, index) => (
            <button
              key={s.id}
              type="button"
              onClick={() => goToStep(index)}
              aria-current={index === activeStep ? "step" : undefined}
              aria-label={`Go to ${s.label}`}
              className="group flex min-h-11 min-w-0 flex-1 items-center rounded-full p-1 focus-ring"
            >
              <span
                className="block h-1.5 w-full overflow-hidden rounded-full bg-bg-muted"
                aria-hidden="true"
              >
                <span
                  className="wrapped-seg-fill block h-full rounded-full bg-accent-500"
                  style={{ width: index <= activeStep ? "100%" : "0%" }}
                />
              </span>
            </button>
          ))}
        </nav>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-sm text-fg-muted" aria-live="polite">
            Section {activeStep + 1} of {steps.length}: {steps[activeStep]?.label}
          </p>
          <div className="flex gap-2">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => goToStep(activeStep - 1)}
              disabled={activeStep === 0}
              className="touch-target"
              aria-keyshortcuts="ArrowLeft"
              startIcon={<ChevronLeft size={16} aria-hidden="true" />}
            >
              Back
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => goToStep(activeStep + 1)}
              disabled={activeStep === steps.length - 1}
              className="touch-target"
              aria-keyshortcuts="ArrowRight"
              endIcon={<ChevronRight size={16} aria-hidden="true" />}
            >
              Next
            </Button>
          </div>
        </div>
      </div>

      <div className="space-y-4">
        {visibleSections.map((section) => (
          <Fragment key={section.id}>{section.render(sectionRenderContext)}</Fragment>
        ))}
      </div>
    </section>
  );
}
