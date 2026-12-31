import { HttpResponse, http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EPISODE_ID, makeSeason, SHOW_ID } from "../test/fixtures";
import { server } from "../test/server";
import {
  API_FETCH_TIMEOUT_MS,
  ApiError,
  api,
  pageQuery,
  parseApiErrorDetail,
  parseEditRevision,
  resetApiClientState,
  resetUnauthorizedSignal,
  setCsrfRefreshHandler,
  setUnauthorizedHandler,
  subscribeUnauthorized,
  TimeoutError,
} from "./client";
import { getCsrfToken, setCsrfToken } from "./csrf";

describe("api.readyz", () => {
  it("returns the ok payload from the root /readyz path", async () => {
    server.use(
      http.get("/readyz", () =>
        HttpResponse.json({
          status: "ok",
          checks: { database: "ok", valkey: "ok" },
        }),
      ),
    );

    await expect(api.readyz()).resolves.toEqual({
      status: "ok",
      checks: { database: "ok", valkey: "ok" },
    });
  });

  it("returns the degraded checks body instead of throwing on 503", async () => {
    server.use(
      http.get("/readyz", () =>
        HttpResponse.json(
          {
            status: "degraded",
            checks: { database: "ok", valkey: "unavailable" },
          },
          { status: 503 },
        ),
      ),
    );

    await expect(api.readyz()).resolves.toEqual({
      status: "degraded",
      checks: { database: "ok", valkey: "unavailable" },
    });
  });

  it("rejects when the 503 body carries no checks", async () => {
    server.use(
      http.get("/readyz", () => HttpResponse.json({ setup_complete: false }, { status: 503 })),
    );

    await expect(api.readyz()).rejects.toThrow();
  });
});

describe("api.createEditSession", () => {
  it("posts to the episode edit session path and returns the session", async () => {
    let path = "";
    const session = {
      token: "tok",
      expires_at: "2026-01-02T00:00:00Z",
      base_revision: 3,
      project: { url: "/api/episodes/e/edit/project?browser=1", etag: '"rev-3"' },
      media: [],
      resources: [],
    };
    server.use(
      http.post("/api/episodes/:id/edit/session", ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json(session);
      }),
    );

    await expect(api.createEditSession(EPISODE_ID)).resolves.toEqual(session);
    expect(path).toBe(`/api/episodes/${EPISODE_ID}/edit/session`);
  });
});

describe("generated response parsers", () => {
  it("narrows a save response to the generated revision shape", () => {
    expect(parseEditRevision({ revision: 7 })).toEqual({ revision: 7 });
    expect(parseEditRevision({ revision: "7" })).toBeNull();
    expect(parseEditRevision(null)).toBeNull();
  });

  it("reads detail then code from the canonical error envelope", () => {
    expect(parseApiErrorDetail({ detail: "stale base", code: "conflict" })).toBe("stale base");
    expect(parseApiErrorDetail({ code: "conflict" })).toBe("conflict");
    expect(parseApiErrorDetail({ detail: null })).toBe("");
    expect(parseApiErrorDetail("plain text")).toBe("");
    expect(parseApiErrorDetail(null)).toBe("");
  });
});

describe("pageQuery", () => {
  it("encodes the shared limit/offset window in order", () => {
    expect(pageQuery("/api/shows", { limit: 25, offset: 50 })).toBe(
      "/api/shows?limit=25&offset=50",
    );
    expect(pageQuery(`/api/episodes/${EPISODE_ID}/edit/revisions`, { limit: 3 })).toBe(
      `/api/episodes/${EPISODE_ID}/edit/revisions?limit=3`,
    );
  });

  it("threads paging through the list endpoints", async () => {
    const seen: string[] = [];
    server.use(
      http.get("/api/shows", ({ request }) => {
        seen.push(new URL(request.url).search);
        return HttpResponse.json({ items: [], total: 0 });
      }),
      http.get("/api/episodes/:id/edit/revisions", ({ request }) => {
        seen.push(new URL(request.url).search);
        return HttpResponse.json({ items: [], total: 0 });
      }),
    );

    await api.listShows(25, 50);
    await api.listEditRevisions(EPISODE_ID, 3);

    expect(seen).toEqual(["?limit=25&offset=50", "?limit=3"]);
  });

  it("advances the offset across listAllTracks pages", async () => {
    const seen: string[] = [];
    const tracks = [{ id: "track-1" }, { id: "track-2" }, { id: "track-3" }];
    server.use(
      http.get("/api/episodes/:id/tracks", ({ request }) => {
        const url = new URL(request.url);
        const limit = Number(url.searchParams.get("limit"));
        const offset = Number(url.searchParams.get("offset"));
        seen.push(url.search);
        return HttpResponse.json({
          items: tracks.slice(offset, offset + limit),
          total: tracks.length,
        });
      }),
    );

    await expect(api.listAllTracks(EPISODE_ID, 2)).resolves.toEqual(tracks);
    expect(seen).toEqual(["?limit=2&offset=0", "?limit=2&offset=2"]);
  });
});

describe("api.splitCluster", () => {
  it("posts turn ids without a new cluster when none is given", async () => {
    let path = "";
    let body: unknown = null;
    server.use(
      http.post("/api/episodes/:id/matches/:cluster/split", async ({ request }) => {
        path = new URL(request.url).pathname;
        body = await request.json();
        return HttpResponse.json({ cluster: "SPEAKER_00:s1", moved: 2 });
      }),
    );

    const result = await api.splitCluster(EPISODE_ID, "SPEAKER_00", ["turn-a", "turn-b"]);

    expect(result).toEqual({ cluster: "SPEAKER_00:s1", moved: 2 });
    expect(path).toBe(`/api/episodes/${EPISODE_ID}/matches/SPEAKER_00/split`);
    expect(body).toEqual({ turn_ids: ["turn-a", "turn-b"] });
  });

  it("trims and sends an explicit new cluster name", async () => {
    let body: unknown = null;
    server.use(
      http.post("/api/episodes/:id/matches/:cluster/split", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ cluster: "SPEAKER_00:guest", moved: 1 });
      }),
    );

    const result = await api.splitCluster(
      EPISODE_ID,
      "SPEAKER_00",
      ["turn-a"],
      "  SPEAKER_00:guest  ",
    );

    expect(result).toEqual({ cluster: "SPEAKER_00:guest", moved: 1 });
    expect(body).toEqual({
      turn_ids: ["turn-a"],
      new_cluster: "SPEAKER_00:guest",
    });
  });

  it("encodes the source cluster in the path", async () => {
    let path = "";
    server.use(
      http.post("/api/episodes/:id/matches/:cluster/split", ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json({ cluster: "SPEAKER_00:s1:s1", moved: 1 });
      }),
    );

    await api.splitCluster(EPISODE_ID, "SPEAKER_00:s1", ["turn-a"]);

    expect(path).toBe(
      `/api/episodes/${EPISODE_ID}/matches/${encodeURIComponent("SPEAKER_00:s1")}/split`,
    );
  });
});

describe("api.deleteEpisode", () => {
  it("sends DELETE to the episode path and resolves on 204", async () => {
    let method = "";
    let path = "";
    server.use(
      http.delete("/api/episodes/:id", ({ request }) => {
        method = request.method;
        path = new URL(request.url).pathname;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    await expect(api.deleteEpisode(EPISODE_ID)).resolves.toBeUndefined();
    expect(method).toBe("DELETE");
    expect(path).toBe(`/api/episodes/${EPISODE_ID}`);
  });

  it("rejects with the API error message on failure", async () => {
    server.use(
      http.delete("/api/episodes/:id", () =>
        HttpResponse.json(
          { code: "StorageError", detail: "object storage is unavailable" },
          { status: 500 },
        ),
      ),
    );

    const error = await api.deleteEpisode(EPISODE_ID).catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(500);
    expect((error as Error).message).toBe("object storage is unavailable");
  });
});

// One smoke test only: the create/rename/delete/assign/upload pass-throughs
// are covered end-to-end by the ShowPage season flows.
describe("api seasons", () => {
  it("lists seasons for a show", async () => {
    const season = makeSeason({ name: "Season 7", episode_count: 3 });
    let path = "";
    server.use(
      http.get("/api/shows/:showId/seasons", ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json([season]);
      }),
    );
    await expect(api.listSeasons(SHOW_ID)).resolves.toEqual([season]);
    expect(path).toBe(`/api/shows/${SHOW_ID}/seasons`);
  });
});

describe("api client F2 contract (fake fetch)", () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  function fakeResponse(status: number, body: string): Response {
    return {
      status,
      ok: status >= 200 && status < 300,
      statusText: status === 500 ? "Internal Server Error" : "OK",
      text: () => Promise.resolve(body),
    } as unknown as Response;
  }

  // A fetch that never settles until its signal aborts, rejecting with the
  // signal reason exactly like platform fetch.
  function pendingUntilAbort(init?: RequestInit): Promise<Response> {
    return new Promise<Response>((_resolve, reject) => {
      const signal = init?.signal;
      if (!signal) return;
      if (signal.aborted) {
        reject(signal.reason);
        return;
      }
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    });
  }

  // Headers resolve immediately; the body read stays pending until abort.
  function responseWithPendingBody(init?: RequestInit): Response {
    const signal = init?.signal;
    return {
      status: 200,
      ok: true,
      text: () =>
        new Promise<string>((_resolve, reject) => {
          if (!signal) return;
          if (signal.aborted) {
            reject(signal.reason);
            return;
          }
          signal.addEventListener("abort", () => reject(signal.reason), { once: true });
        }),
    } as unknown as Response;
  }

  // A body that would only complete at 60s (a slow drip past any 30s deadline).
  function dripResponse(init?: RequestInit): Response {
    const signal = init?.signal;
    return {
      status: 200,
      ok: true,
      text: () =>
        new Promise<string>((resolve, reject) => {
          const timer = setTimeout(() => resolve(JSON.stringify({ status: "ok" })), 60_000);
          const onAbort = () => {
            clearTimeout(timer);
            reject(signal?.reason);
          };
          if (signal?.aborted) {
            onAbort();
            return;
          }
          signal?.addEventListener("abort", onAbort, { once: true });
        }),
    } as unknown as Response;
  }

  function lastInit(): RequestInit {
    return fetchMock.mock.calls.at(-1)?.[1] as RequestInit;
  }

  it("resolves parsed JSON with a composed internal signal and explicit credentials", async () => {
    const caller = new AbortController();
    fetchMock.mockResolvedValue(fakeResponse(200, JSON.stringify({ status: "ok" })));

    await expect(api.health(caller.signal)).resolves.toEqual({ status: "ok" });
    const init = lastInit();
    expect(init.credentials).toBe("same-origin");
    expect(init.signal).toBeInstanceOf(AbortSignal);
    expect(init.signal).not.toBe(caller.signal);
    expect(init.signal?.aborted).toBe(false);
    expect((init.headers as Headers).get("Accept")).toBe(
      "application/problem+json, application/json",
    );
  });

  it("resolves a 200 with an empty body as undefined without parsing", async () => {
    fetchMock.mockResolvedValue(fakeResponse(200, ""));
    await expect(api.health()).resolves.toBeUndefined();
  });

  it.each([
    [
      "deleteSeason",
      () => api.deleteSeason(SHOW_ID, "season-1"),
      `/api/shows/${SHOW_ID}/seasons/season-1`,
    ],
    ["deleteEpisode", () => api.deleteEpisode(EPISODE_ID), `/api/episodes/${EPISODE_ID}`],
    ["deletePerson", () => api.deletePerson("person-1"), "/api/people/person-1"],
  ])("%s resolves undefined on 204 without reading the body", async (_name, call, path) => {
    const text = vi.fn(() => Promise.reject(new Error("204 body must not be read")));
    fetchMock.mockResolvedValue({ status: 204, ok: true, text } as unknown as Response);

    await expect(call()).resolves.toBeUndefined();
    expect(text).not.toHaveBeenCalled();
    const [url, init] = fetchMock.mock.calls.at(-1) as unknown as [string, RequestInit];
    expect(url).toBe(path);
    expect(init.method).toBe("DELETE");
    expect(init.credentials).toBe("same-origin");
  });

  it("dual-reads the house {code, detail} shape into ApiError code/detail", async () => {
    const body = { code: "StorageError", detail: "object storage is unavailable" };
    fetchMock.mockResolvedValue(fakeResponse(500, JSON.stringify(body)));

    const error = await api.getEpisode(EPISODE_ID).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(500);
    expect(apiError.code).toBe("StorageError");
    expect(apiError.detail).toBe("object storage is unavailable");
    expect(apiError.message).toBe("object storage is unavailable");
    expect(apiError.fields).toEqual({});
    expect(apiError.body).toEqual(body);
  });

  it("reads canonical field errors and keeps them in the message", async () => {
    const body = {
      code: "ValidationError",
      detail: "request validation failed",
      errors: [
        { field: "name", code: "missing", detail: "is required" },
        { field: "title", code: "string_too_short", detail: "is too short" },
      ],
    };
    fetchMock.mockResolvedValue(fakeResponse(422, JSON.stringify(body)));

    const error = await api.getEpisode(EPISODE_ID).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(422);
    expect(apiError.code).toBe("ValidationError");
    expect(apiError.detail).toBe("request validation failed");
    expect(apiError.fields).toEqual({ name: ["is required"], title: ["is too short"] });
    expect(apiError.message).toBe("is required; is too short");
    expect(apiError.body).toEqual(body);
  });

  it("falls back to the status-carrying message for non-JSON error bodies", async () => {
    fetchMock.mockResolvedValue(fakeResponse(500, "boom"));

    const error = await api.getEpisode(EPISODE_ID).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(500);
    expect(apiError.message).toBe("Request failed (500)");
    expect(apiError.body).toBe("boom");
    expect(apiError.code).toBe("http_500");
  });

  it("classifies network failure as a status-0 network_error ApiError", async () => {
    const failure = new TypeError("Failed to fetch");
    fetchMock.mockRejectedValue(failure);

    const error = await api.health().catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(0);
    expect(apiError.code).toBe("network_error");
    expect(apiError.message).toBe("Failed to fetch");
    expect(apiError.detail).toBeUndefined();
  });

  it("times out before headers as TimeoutError", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((_url: string, init?: RequestInit) => pendingUntilAbort(init));

    const captured = api.health().catch((caught: unknown) => caught);
    await vi.advanceTimersByTimeAsync(API_FETCH_TIMEOUT_MS);
    const error = await captured;

    expect(API_FETCH_TIMEOUT_MS).toBe(30_000);
    expect(error).toBeInstanceOf(TimeoutError);
    const timeout = error as TimeoutError;
    expect(timeout.timeoutMs).toBe(API_FETCH_TIMEOUT_MS);
    expect(timeout.message).toBe("Request timed out after 30000ms");
  });

  it("times out during the body read as TimeoutError, not a raw abort", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((_url: string, init?: RequestInit) =>
      Promise.resolve(responseWithPendingBody(init)),
    );

    const captured = api.health().catch((caught: unknown) => caught);
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(API_FETCH_TIMEOUT_MS);
    const error = await captured;

    expect(error).toBeInstanceOf(TimeoutError);
    expect((error as TimeoutError).timeoutMs).toBe(API_FETCH_TIMEOUT_MS);
  });

  it("aborts a slow-drip body past the deadline as timeout, never success", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((_url: string, init?: RequestInit) =>
      Promise.resolve(dripResponse(init)),
    );

    const captured = api.health().catch((caught: unknown) => caught);
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(API_FETCH_TIMEOUT_MS);
    const error = await captured;

    expect(error).toBeInstanceOf(TimeoutError);
    expect((error as Error).message).toBe("Request timed out after 30000ms");
  });

  it("classifies network failure during the body read as network_error", async () => {
    const failure = new TypeError("body stream failed");
    fetchMock.mockResolvedValue({
      status: 200,
      ok: true,
      text: () => Promise.reject(failure),
    } as unknown as Response);

    const error = await api.health().catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(0);
    expect(apiError.code).toBe("network_error");
    expect(apiError.message).toBe("body stream failed");
  });

  it("rethrows the caller abort reason unchanged, distinct from timeout", async () => {
    const caller = new AbortController();
    fetchMock.mockImplementation((_url: string, init?: RequestInit) => pendingUntilAbort(init));

    const reason = new Error("cancelled by caller");
    const request = api.health(caller.signal);
    caller.abort(reason);

    await expect(request).rejects.toBe(reason);
    expect(lastInit().signal).not.toBe(caller.signal);
    expect((lastInit().signal as AbortSignal).aborted).toBe(true);
  });

  it("rejects with the reason when the caller signal is already aborted", async () => {
    const caller = new AbortController();
    const reason = new Error("already cancelled");
    caller.abort(reason);
    fetchMock.mockImplementation((_url: string, init?: RequestInit) => pendingUntilAbort(init));

    await expect(api.health(caller.signal)).rejects.toBe(reason);
  });

  it("rethrows the caller reason on abort during the body read", async () => {
    const caller = new AbortController();
    fetchMock.mockImplementation((_url: string, init?: RequestInit) =>
      Promise.resolve(responseWithPendingBody(init)),
    );

    const reason = new Error("cancelled while reading body");
    const request = api.health(caller.signal);
    await new Promise<void>((resolve) => {
      setTimeout(() => resolve(), 0);
    });
    caller.abort(reason);

    await expect(request).rejects.toBe(reason);
  });
});

describe("api client auth/CSRF handling", () => {
  it("adds X-CSRF-Token only on mutating methods when a token is present", async () => {
    const seen: Array<{ method: string; header: string | null }> = [];
    server.use(
      http.get("/api/shows", ({ request }) => {
        seen.push({ method: "GET", header: request.headers.get("x-csrf-token") });
        return HttpResponse.json({ items: [], total: 0, limit: 100, offset: 0 });
      }),
      http.post("/api/shows", ({ request }) => {
        seen.push({ method: "POST", header: request.headers.get("x-csrf-token") });
        return HttpResponse.json({});
      }),
      http.patch("/api/shows/:showId/seasons/:seasonId", ({ request }) => {
        seen.push({ method: "PATCH", header: request.headers.get("x-csrf-token") });
        return HttpResponse.json({});
      }),
      http.delete("/api/episodes/:id", ({ request }) => {
        seen.push({ method: "DELETE", header: request.headers.get("x-csrf-token") });
        return new HttpResponse(null, { status: 204 });
      }),
    );

    // Token absent: mutating requests carry no CSRF header (disabled default).
    await api.createShow("No auth");
    expect(seen.at(-1)).toEqual({ method: "POST", header: null });

    setCsrfToken("csrf-client");
    await api.listShows();
    await api.createShow("With auth");
    await api.renameSeason(SHOW_ID, "season-1", "Renamed");
    await api.deleteEpisode(EPISODE_ID);
    expect(seen.slice(-4)).toEqual([
      { method: "GET", header: null },
      { method: "POST", header: "csrf-client" },
      { method: "PATCH", header: "csrf-client" },
      { method: "DELETE", header: "csrf-client" },
    ]);
  });

  it("stores the CSRF token from the session probe and sends it on logout", async () => {
    let logoutHeader: string | null = null;
    server.use(
      http.get("/api/auth/session", () =>
        HttpResponse.json({
          auth_enabled: true,
          authenticated: true,
          user: { email: "ada@example.test", name: "Ada Lovelace", preferred_username: "ada" },
          csrf_token: "csrf-session",
        }),
      ),
      http.post("/api/auth/logout", ({ request }) => {
        logoutHeader = request.headers.get("x-csrf-token");
        return new HttpResponse(null, { status: 204 });
      }),
    );

    await api.session();
    expect(getCsrfToken()).toBe("csrf-session");

    await api.logout();
    expect(logoutHeader).toBe("csrf-session");
    expect(getCsrfToken()).toBeNull();
  });

  it("clears a stale CSRF token when the session probe reports auth disabled", async () => {
    setCsrfToken("stale-token");
    server.use(
      http.get("/api/auth/session", () =>
        HttpResponse.json({
          auth_enabled: false,
          authenticated: false,
          user: null,
          csrf_token: null,
        }),
      ),
    );

    await api.session();
    expect(getCsrfToken()).toBeNull();
  });

  it("notifies the unauthorized hook on 401 but not for the session probe itself", async () => {
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);
    server.use(
      http.get("/api/episodes/:id", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
      http.get("/api/auth/session", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );

    await expect(api.getEpisode(EPISODE_ID)).rejects.toBeInstanceOf(ApiError);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);

    await expect(api.session()).rejects.toBeInstanceOf(ApiError);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it("notifies unauthorized once for concurrent 401 storm, then again after recovery reset", async () => {
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);
    server.use(
      http.get("/api/episodes/:id", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
      http.get("/api/shows", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );

    await Promise.allSettled([api.getEpisode(EPISODE_ID), api.listShows()]);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);

    // Recovery (router resets latch after authenticated session) allows a later
    // 401 flight to notify again.
    resetUnauthorizedSignal();
    await expect(api.getEpisode(EPISODE_ID)).rejects.toBeInstanceOf(ApiError);
    expect(onUnauthorized).toHaveBeenCalledTimes(2);
  });
});

describe("api client CSRF refresh-and-retry", () => {
  const session = {
    auth_enabled: true,
    authenticated: true,
    user: { email: "ada@example.test", name: "Ada Lovelace", preferred_username: "ada" },
    csrf_token: "fresh-csrf",
  };

  it("retries a CSRF 403 exactly once with the refreshed token", async () => {
    setCsrfToken("stale-csrf");
    const seen: Array<string | null> = [];
    let attempts = 0;
    server.use(
      http.get("/api/auth/session", () => HttpResponse.json(session)),
      http.post("/api/shows", ({ request }) => {
        seen.push(request.headers.get("x-csrf-token"));
        attempts += 1;
        if (attempts === 1) {
          return HttpResponse.json(
            { code: "csrf_invalid", detail: "CSRF token missing or invalid" },
            { status: 403 },
          );
        }
        return HttpResponse.json({ id: "show-1" });
      }),
    );

    await expect(api.createShow("Retry me")).resolves.toEqual({ id: "show-1" });
    expect(seen).toEqual(["stale-csrf", "fresh-csrf"]);
    expect(getCsrfToken()).toBe("fresh-csrf");
  });

  it("surfaces the second CSRF 403 without a third attempt", async () => {
    setCsrfToken("stale-csrf");
    let attempts = 0;
    server.use(
      http.get("/api/auth/session", () => HttpResponse.json(session)),
      http.post("/api/shows", () => {
        attempts += 1;
        return HttpResponse.json(
          { code: "csrf_invalid", detail: "CSRF token missing or invalid" },
          { status: 403 },
        );
      }),
    );

    const error = await api.createShow("Still rejected").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(403);
    expect(attempts).toBe(2);
  });

  it("does not retry a 403 that is not a CSRF rejection", async () => {
    let attempts = 0;
    server.use(
      http.post("/api/shows", () => {
        attempts += 1;
        return HttpResponse.json({ code: "forbidden", detail: "not allowed" }, { status: 403 });
      }),
    );

    await expect(api.createShow("Denied")).rejects.toBeInstanceOf(ApiError);
    expect(attempts).toBe(1);
  });
});

describe("unauthorized signal adapters", () => {
  it("unsubscribe clears handler only when it is still active", async () => {
    const first = vi.fn();
    const second = vi.fn();
    const unsubscribeFirst = subscribeUnauthorized(first);
    const unsubscribeSecond = subscribeUnauthorized(second);

    // stale unsubscribe must not clear the newer handler
    unsubscribeFirst();

    server.use(
      http.get("/api/episodes/:id", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );
    await expect(api.getEpisode(EPISODE_ID)).rejects.toBeInstanceOf(ApiError);
    expect(second).toHaveBeenCalledTimes(1);
    expect(first).not.toHaveBeenCalled();

    unsubscribeSecond();
  });
});

describe("resetApiClientState", () => {
  it("clears token, unauthorized handler/latch, and CSRF refresh override", async () => {
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);
    setCsrfToken("stale");
    setCsrfRefreshHandler(async () => "injected");

    resetApiClientState();

    expect(getCsrfToken()).toBeNull();
    // The injected refresh override is gone, so a CSRF 403 falls back to the
    // default session-probe refresh path (observable via the probe request).
    setCsrfToken("stale-csrf");
    let sessionProbes = 0;
    let attempts = 0;
    server.use(
      http.get("/api/auth/session", () => {
        sessionProbes += 1;
        return HttpResponse.json({
          auth_enabled: true,
          authenticated: true,
          user: { email: "a@b.test", name: "A", preferred_username: "a" },
          csrf_token: "fresh",
        });
      }),
      http.post("/api/shows", () => {
        attempts += 1;
        if (attempts === 1) {
          return HttpResponse.json(
            { code: "csrf_invalid", detail: "CSRF token missing or invalid" },
            { status: 403 },
          );
        }
        return HttpResponse.json({ id: "show-1" });
      }),
    );

    await expect(api.createShow("Retry me")).resolves.toEqual({ id: "show-1" });
    expect(sessionProbes).toBe(1);
    expect(attempts).toBe(2);
    expect(getCsrfToken()).toBe("fresh");

    // Unauthorized handler was cleared too.
    server.use(
      http.get("/api/episodes/:id", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );
    await expect(api.getEpisode(EPISODE_ID)).rejects.toBeInstanceOf(ApiError);
    expect(onUnauthorized).not.toHaveBeenCalled();
  });
});
