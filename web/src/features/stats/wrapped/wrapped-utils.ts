import type { CoverageStats, PairOverlap, PersonStats } from "../../../api/types";

/**
 * Warm, human phrasing helpers for the Wrapped stats view. Everything here
 * is pure so the superlative and copy-summary logic can be unit-tested
 * without rendering.
 */

/** Seconds in friendly units: "3h 11m", "42m", "35s", "0s". Never shows raw seconds alone past a minute. */
export function formatHumanDuration(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return "0s";
  const rounded = Math.round(totalSeconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const seconds = rounded % 60;
  if (hours > 0) return minutes > 0 ? `${hours}h ${minutes}m` : `${hours}h`;
  if (minutes > 0) return `${minutes}m ${seconds}s`;
  return `${seconds}s`;
}

export function formatPct(value: number): string {
  return `${value.toFixed(1)}%`;
}

export interface Superlative {
  key: string;
  label: string;
  /** Every person tied at the top value (tie-safe). Empty when nobody qualifies. */
  winners: PersonStats[];
  /** Human-readable winning value, e.g. "1h 5m" or "182/min". */
  valueText: string;
  /** True when the winning value is zero/none — the copy then celebrates the opposite. */
  isZero: boolean;
}

function topPersons(persons: PersonStats[], value: (p: PersonStats) => number): PersonStats[] {
  if (persons.length === 0) return [];
  const max = Math.max(...persons.map(value));
  if (!Number.isFinite(max)) return [];
  return persons.filter((p) => value(p) === max);
}

function superlative(
  key: string,
  label: string,
  persons: PersonStats[],
  value: (p: PersonStats) => number,
  format: (n: number) => string,
): Superlative {
  const winners = topPersons(persons, value);
  const top = winners.length > 0 ? value(winners[0] as PersonStats) : 0;
  return { key, label, winners, valueText: format(top), isZero: top <= 0 };
}

/**
 * The six Wrapped superlatives, computed from the same person fields the
 * stats tables show. Ties list every winner instead of picking one.
 */
export function computeSuperlatives(persons: PersonStats[]): Superlative[] {
  return [
    superlative("talkative", "Most talkative", persons, (p) => p.speaking_s, formatHumanDuration),
    superlative(
      "fastest",
      "Fastest talker",
      persons,
      (p) => p.words_per_minute,
      (n) => `${Math.round(n)}/min`,
    ),
    superlative(
      "words",
      "Most words",
      persons,
      (p) => p.words,
      (n) => n.toLocaleString(),
    ),
    superlative(
      "monologue",
      "Longest monologue",
      persons,
      (p) => p.longest_monologue_s,
      formatHumanDuration,
    ),
    superlative(
      "backchannel",
      "Backchannel champion",
      persons,
      (p) => p.backchannels,
      (n) => `${n}`,
    ),
    superlative(
      "interruptions",
      "Interruption leader",
      persons,
      (p) => p.interruptions,
      (n) => `${n}`,
    ),
  ];
}

export function winnerNames(winners: PersonStats[]): string {
  return winners.map((p) => p.person_name).join(" & ");
}

/** Unordered talk-over pairs, biggest overlap first (mirrors StatsPanel). */
export interface UnorderedPair {
  first: string;
  second: string;
  seconds: number;
  events: number;
}

export function unorderedPairs(pairwise: PairOverlap[]): UnorderedPair[] {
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

/**
 * The mic-bleed caveat for every overlap/interruption number, paraphrased
 * from the API schema descriptions and services/stats.py: raw speaking
 * unions, sub-0.3s stretches excluded, bleed makes it an upper bound.
 */
export const OVERLAP_CAVEAT =
  "Counted on raw speaking unions with sub-0.3s stretches excluded. " +
  "Microphone bleed inflates this number, so read it as an upper bound — " +
  "at most this much talking over each other, quite possibly less.";

export interface WrappedSummaryInput {
  scopeLabel: string;
  runtimeS: number;
  speechS: number;
  silenceS: number;
  overlappedPctRuntime: number;
  persons: PersonStats[];
  coverage: CoverageStats;
  episodeCount?: number;
}

/** Plain-text TL;DR used by the "Copy summary" button. No network involved. */
export function buildSummaryText(input: WrappedSummaryInput): string {
  const lines: string[] = [];
  const scope =
    input.episodeCount != null && input.episodeCount > 0
      ? `${input.scopeLabel} \u00b7 ${input.episodeCount} episodes`
      : input.scopeLabel;
  lines.push(`Wrapped \u2014 ${scope}: the recap`);
  lines.push(
    `Runtime ${formatHumanDuration(input.runtimeS)} \u00b7 speaking ${formatHumanDuration(input.speechS)} \u00b7 silence ${formatHumanDuration(input.silenceS)}.`,
  );
  const [talkative, fastest, monologue] = computeSuperlatives(input.persons);
  if (talkative && !talkative.isZero && talkative.winners.length > 0) {
    lines.push(
      `Most talkative: ${winnerNames(talkative.winners)} (${talkative.valueText} of speaking).`,
    );
  }
  const extras: string[] = [];
  if (fastest && !fastest.isZero && fastest.winners.length > 0) {
    extras.push(`fastest ${winnerNames(fastest.winners)} at ${fastest.valueText}`);
  }
  if (monologue && !monologue.isZero && monologue.winners.length > 0) {
    extras.push(`longest monologue ${winnerNames(monologue.winners)} (${monologue.valueText})`);
  }
  if (extras.length > 0) lines.push(`Also: ${extras.join("; ")}.`);
  lines.push(
    `Talking over each other: ${formatPct(input.overlappedPctRuntime)} of runtime (upper bound; mic bleed counts in).`,
  );
  lines.push(
    `Attributed segments: ${formatPct(input.coverage.segments_attributed_pct)} have a name attached.`,
  );
  return lines.join("\n");
}
