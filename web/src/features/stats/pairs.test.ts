import { describe, expect, it } from "vitest";
import type { PairOverlap } from "../../api/types";
import { unorderedPairs } from "./pairs";

function overlap(
  fields: Pick<PairOverlap, "person_name" | "other_person_name"> & Partial<PairOverlap>,
): PairOverlap {
  return {
    person_id: "00000000-0000-4000-8000-000000000000",
    other_person_id: "00000000-0000-4000-8000-000000000001",
    overlap_s: 0,
    events: 0,
    ...fields,
  };
}

describe("unorderedPairs", () => {
  it("returns nothing for an empty list", () => {
    expect(unorderedPairs([])).toEqual([]);
  });

  it("merges both directions into one sorted pair, summing events and keeping the first row's seconds", () => {
    const pairs = unorderedPairs([
      overlap({ person_name: "Ben", other_person_name: "Ada", overlap_s: 12, events: 2 }),
      overlap({ person_name: "Ada", other_person_name: "Ben", overlap_s: 99, events: 3 }),
    ]);
    expect(pairs).toEqual([{ first: "Ada", second: "Ben", seconds: 12, events: 5 }]);
  });

  it("sorts pairs by descending overlap seconds", () => {
    const pairs = unorderedPairs([
      overlap({ person_name: "Ada", other_person_name: "Ben", overlap_s: 5, events: 1 }),
      overlap({ person_name: "Cid", other_person_name: "Dee", overlap_s: 30, events: 1 }),
      overlap({ person_name: "Eve", other_person_name: "Fay", overlap_s: 12, events: 1 }),
    ]);
    expect(pairs.map((pair) => pair.seconds)).toEqual([30, 12, 5]);
    expect(pairs.map((pair) => pair.first)).toEqual(["Cid", "Eve", "Ada"]);
  });

  it("keeps first-seen order for equal seconds", () => {
    const pairs = unorderedPairs([
      overlap({ person_name: "Cid", other_person_name: "Dee", overlap_s: 10, events: 1 }),
      overlap({ person_name: "Ada", other_person_name: "Ben", overlap_s: 10, events: 1 }),
    ]);
    expect(pairs.map((pair) => pair.first)).toEqual(["Cid", "Ada"]);
  });

  it("is the same function the lazy Wrapped utilities re-export", async () => {
    const wrapped = await import("./wrapped/wrapped-utils");
    expect(wrapped.unorderedPairs).toBe(unorderedPairs);
  });
});
