import { ApiError } from "@jakeperalta7/ui-components/lib/http";
import {
  createQueryClient,
  QUERY_RETRY_LIMIT,
  shouldRetryQuery,
} from "@jakeperalta7/ui-components/lib/query-client";
import { describe, expect, it } from "vitest";
import { queryClient } from "./query-client";
import { QUERY_KEYS } from "./query-keys";

const apiError = (status: number) => new ApiError({ status, message: `status ${status}` });

describe("shouldRetryQuery", () => {
  it("never retries 4xx errors", () => {
    expect(shouldRetryQuery(0, apiError(404))).toBe(false);
    expect(shouldRetryQuery(0, apiError(403))).toBe(false);
  });

  it("retries transient failures at most twice", () => {
    expect(shouldRetryQuery(0, apiError(503))).toBe(true);
    expect(shouldRetryQuery(1, new Error("network"))).toBe(true);
    expect(shouldRetryQuery(2, new Error("network"))).toBe(false);
    expect(QUERY_RETRY_LIMIT).toBe(2);
  });
});

describe("app query client", () => {
  it("uses the shared fleet defaults", () => {
    const defaults = queryClient.getDefaultOptions().queries;
    expect(defaults?.staleTime).toBe(30_000);
    expect(defaults?.refetchOnWindowFocus).toBe(false);
    expect(defaults?.retry).toBe(shouldRetryQuery);
    expect(queryClient.getDefaultOptions().mutations?.retry).toBe(false);
  });

  it("keeps gcTime as the only global override", () => {
    const client = createQueryClient({ gcTime: 60_000 });
    expect(client.getDefaultOptions().queries?.gcTime).toBe(60_000);
    expect(queryClient.getDefaultOptions().queries?.gcTime).toBeUndefined();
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
