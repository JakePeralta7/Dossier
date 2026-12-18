import type { PairOverlap } from "../../api/types";

/** Unordered talk-over pairs, biggest overlap first (shared by the stats panel and Wrapped). */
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
