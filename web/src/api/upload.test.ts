import { afterEach, describe, expect, it, vi } from "vitest";

import { installMockXhr } from "../test/resources-api";
import { setCsrfToken } from "./csrf";
import { setUploadCsrfRefreshHandler, uploadForm } from "./upload";

afterEach(() => {
  setUploadCsrfRefreshHandler(null);
  vi.unstubAllGlobals();
});

describe("uploadForm", () => {
  it("sends the form and resolves the parsed body", async () => {
    const xhr = installMockXhr();
    const pending = uploadForm<{ id: string }>({ path: "/api/shows", form: new FormData() });

    expect(xhr.last().method).toBe("POST");
    expect(xhr.last().url).toBe("/api/shows");
    xhr.last().respond(201, { id: "abc" });

    await expect(pending).resolves.toEqual({ id: "abc" });
  });

  it("sends the CSRF header only when a session token is present", async () => {
    const xhr = installMockXhr();
    const first = uploadForm({ path: "/api/shows", form: new FormData() });
    expect(xhr.last().headers["X-CSRF-Token"]).toBeUndefined();
    xhr.last().respond(200, null);
    await first;

    setCsrfToken("csrf-upload");
    const second = uploadForm({ path: "/api/shows", form: new FormData() });
    expect(xhr.last().headers["X-CSRF-Token"]).toBe("csrf-upload");
    xhr.last().respond(200, null);
    await second;
  });

  it("reports progress from the upload events", async () => {
    const xhr = installMockXhr();
    const seen: number[] = [];
    const pending = uploadForm({
      path: "/api/shows",
      form: new FormData(),
      onProgress: (percent) => seen.push(percent),
    });

    xhr.last().progress(25, 100);
    xhr.last().progress(100, 100);
    xhr.last().respond(200, null);

    await pending;
    expect(seen).toEqual([25, 100]);
  });

  it("explains a truncated multipart body instead of echoing the parser", async () => {
    const xhr = installMockXhr();
    const pending = uploadForm({ path: "/api/shows", form: new FormData() });

    xhr.last().respond(400, { detail: "There was an error parsing the body" });

    await expect(pending).rejects.toThrow(/interrupted before it finished/);
  });

  it("keeps other error envelopes as they are", async () => {
    const xhr = installMockXhr();
    const pending = uploadForm({ path: "/api/shows", form: new FormData() });

    xhr.last().respond(422, { code: "InvalidMediaError", detail: "could not read a.mov" });

    await expect(pending).rejects.toThrow("could not read a.mov");
  });

  it("rejects with an AbortError when the signal fires", async () => {
    installMockXhr();
    const controller = new AbortController();
    const pending = uploadForm({
      path: "/api/shows",
      form: new FormData(),
      signal: controller.signal,
    });

    controller.abort();

    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });

  it("retries once after a CSRF 403 by refreshing the token", async () => {
    const xhr = installMockXhr();
    setCsrfToken("stale");
    const refresh = vi.fn(async () => {
      setCsrfToken("fresh");
      return "fresh";
    });
    setUploadCsrfRefreshHandler(refresh);

    const pending = uploadForm<{ id: string }>({ path: "/api/shows", form: new FormData() });

    expect(xhr.records).toHaveLength(1);
    expect(xhr.records[0].headers["X-CSRF-Token"]).toBe("stale");
    xhr.records[0].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    await vi.waitFor(() => expect(xhr.records).toHaveLength(2));
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(xhr.records[1].headers["X-CSRF-Token"]).toBe("fresh");

    xhr.records[1].respond(201, { id: "abc" });
    await expect(pending).resolves.toEqual({ id: "abc" });
  });

  it("surfaces the second CSRF failure without retrying again", async () => {
    const xhr = installMockXhr();
    setCsrfToken("stale");
    const refresh = vi.fn(async () => {
      setCsrfToken("fresh");
      return "fresh";
    });
    setUploadCsrfRefreshHandler(refresh);

    const pending = uploadForm({ path: "/api/shows", form: new FormData() });
    const observed = pending.catch((error: unknown) => error);
    xhr.records[0].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    await vi.waitFor(() => expect(xhr.records).toHaveLength(2));
    xhr.records[1].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    const error = await observed;
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(xhr.records).toHaveLength(2);
    expect(error).toMatchObject({ status: 403, code: "csrf_invalid" });
  });

  it("does not retry a non-CSRF 403", async () => {
    const xhr = installMockXhr();
    setCsrfToken("token");
    const refresh = vi.fn(async () => "fresh");
    setUploadCsrfRefreshHandler(refresh);

    const pending = uploadForm({ path: "/api/shows", form: new FormData() });
    xhr.records[0].respond(403, { code: "forbidden", detail: "Nope" });

    await expect(pending).rejects.toMatchObject({ status: 403, code: "forbidden" });
    expect(refresh).not.toHaveBeenCalled();
    expect(xhr.records).toHaveLength(1);
  });

  it("surfaces the original CSRF error when refresh fails", async () => {
    const xhr = installMockXhr();
    setCsrfToken("stale");
    setUploadCsrfRefreshHandler(async () => {
      throw new Error("probe failed");
    });

    const pending = uploadForm({ path: "/api/shows", form: new FormData() });
    xhr.records[0].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    await expect(pending).rejects.toMatchObject({ status: 403, code: "csrf_invalid" });
    expect(xhr.records).toHaveLength(1);
  });

  it("surfaces the original CSRF error when refresh returns no token", async () => {
    const xhr = installMockXhr();
    setCsrfToken("stale");
    setUploadCsrfRefreshHandler(async () => null);

    const pending = uploadForm({ path: "/api/shows", form: new FormData() });
    xhr.records[0].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    await expect(pending).rejects.toMatchObject({ status: 403, code: "csrf_invalid" });
    expect(xhr.records).toHaveLength(1);
  });

  it("rejects with AbortError when aborted while refreshing CSRF", async () => {
    const xhr = installMockXhr();
    const controller = new AbortController();
    setCsrfToken("stale");
    let resolveRefresh!: (value: string | null) => void;
    setUploadCsrfRefreshHandler(
      () =>
        new Promise<string | null>((resolve) => {
          resolveRefresh = resolve;
        }),
    );

    const pending = uploadForm({
      path: "/api/shows",
      form: new FormData(),
      signal: controller.signal,
    });
    const observed = pending.catch((error: unknown) => error);
    xhr.records[0].respond(403, { code: "csrf_invalid", detail: "CSRF token invalid" });

    await vi.waitFor(() => expect(xhr.records).toHaveLength(1));
    controller.abort();
    resolveRefresh("fresh");

    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    expect(await observed).toMatchObject({ name: "AbortError" });
    expect(xhr.records).toHaveLength(1);
  });
});
