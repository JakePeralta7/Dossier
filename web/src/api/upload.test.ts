import { afterEach, describe, expect, it, vi } from "vitest";

import { installMockXhr } from "../test/resources-api";
import { setCsrfToken } from "./csrf";
import { uploadForm } from "./upload";

afterEach(() => {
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
});
