import { describe, expect, it } from "vitest";
import { ApiError } from "./errors";
import { createQueryClient, shouldRetryQuery } from "./query-client";
import { QUERY_KEYS } from "./query-keys";

describe("shouldRetryQuery", () => {
  it("never retries 4xx ApiErrors", () => {
    expect(shouldRetryQuery(0, new ApiError(404, "missing", null))).toBe(false);
    expect(shouldRetryQuery(0, new ApiError(403, "denied", null))).toBe(false);
  });

  it("retries transient failures at most twice", () => {
    expect(shouldRetryQuery(0, new ApiError(503, "down", null))).toBe(true);
    expect(shouldRetryQuery(1, new Error("network"))).toBe(true);
    expect(shouldRetryQuery(2, new Error("network"))).toBe(false);
  });
});

describe("createQueryClient", () => {
  it("uses fleet defaults: 30s staleTime, no focus refetch, no mutation retry", () => {
    const client = createQueryClient();
    const queryDefaults = client.getDefaultOptions().queries;
    const mutationDefaults = client.getDefaultOptions().mutations;
    expect(queryDefaults?.staleTime).toBe(30_000);
    expect(queryDefaults?.refetchOnWindowFocus).toBe(false);
    expect(mutationDefaults?.retry).toBe(false);
  });
});

describe("QUERY_KEYS", () => {
  it("produces stable hierarchical tuples", () => {
    expect(QUERY_KEYS.shows.detail("s1")).toEqual(["shows", "s1"]);
    expect(QUERY_KEYS.episodes.matches("e1")).toEqual(["episodes", "e1", "matches"]);
    expect(QUERY_KEYS.people.voiceprints("p1")).toEqual(["people", "detail", "p1", "voiceprints"]);
    expect(QUERY_KEYS.jobs.list({ status: "running", limit: 6 })).toEqual([
      "jobs",
      "list",
      "",
      "running",
      "",
      6,
      0,
    ]);
  });
});
