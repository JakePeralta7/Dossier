import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchAsFile } from "./streamImport";

const bytes = (text: string): Uint8Array => Uint8Array.from(text, (char) => char.charCodeAt(0));

interface FakeReader {
  read: ReturnType<typeof vi.fn>;
  cancel: ReturnType<typeof vi.fn>;
  releaseLock: ReturnType<typeof vi.fn>;
}

function fakeReader(chunks: Uint8Array[]): FakeReader {
  let index = 0;
  return {
    read: vi.fn(async () => {
      if (index < chunks.length) {
        const value = chunks[index];
        index += 1;
        return { done: false, value };
      }
      return { done: true, value: undefined };
    }),
    cancel: vi.fn(async () => {}),
    releaseLock: vi.fn(),
  };
}

function fakeResponse(
  reader: FakeReader,
  options: { status?: number; contentLength?: number | null } = {},
): Response {
  const status = options.status ?? 200;
  const contentLength = "contentLength" in options ? options.contentLength : null;
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {
      get: (name: string) =>
        name.toLowerCase() === "content-length" && contentLength != null
          ? String(contentLength)
          : null,
    },
    body: { getReader: () => reader },
  } as unknown as Response;
}

function stubFetch(response: Response): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async () => response);
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("fetchAsFile", () => {
  it("assembles uneven chunks into a File with exact name, size and bytes", async () => {
    const chunks = [bytes("hello "), bytes("streamed "), bytes("world!")];
    const total = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
    const fetchMock = stubFetch(fakeResponse(fakeReader(chunks), { contentLength: total }));
    const progress: [number, number | null][] = [];

    const file = await fetchAsFile("/api/episodes/e/edit/media/a.mp4?token=tok", "a.mp4", window, {
      onProgress: (received, expected) => progress.push([received, expected]),
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/episodes/e/edit/media/a.mp4?token=tok",
      expect.objectContaining({}),
    );
    expect(file.name).toBe("a.mp4");
    expect(file.size).toBe(total);
    expect(file).toBeInstanceOf(window.File);
    expect(await file.text()).toBe("hello streamed world!");
    // Progress reports each chunk as it arrives and ends at the total.
    expect(progress[progress.length - 1]).toEqual([total, total]);
    expect(progress.map(([received]) => received)).toEqual([6, 15, total]);
    expect(progress.every(([, expected]) => expected === total)).toBe(true);
  });

  it("falls back to the parent File when the frame window has none", async () => {
    const chunks = [bytes("abc"), bytes("defg")];
    stubFetch(fakeResponse(fakeReader(chunks), { contentLength: 7 }));

    const file = await fetchAsFile("/x.bin", "x.bin", {} as Window);

    expect(file.name).toBe("x.bin");
    expect(file.size).toBe(7);
    expect(file).toBeInstanceOf(globalThis.File);
    expect(await file.text()).toBe("abcdefg");
  });

  it("reports a null total when Content-Length is absent", async () => {
    stubFetch(fakeResponse(fakeReader([bytes("ab"), bytes("c")]), { contentLength: null }));
    const progress: [number, number | null][] = [];

    const file = await fetchAsFile("/x.bin", "x.bin", window, {
      onProgress: (received, expected) => progress.push([received, expected]),
    });

    expect(file.size).toBe(3);
    expect(progress).toEqual([
      [2, null],
      [3, null],
    ]);
  });

  it("throws with the HTTP status on a non-ok response", async () => {
    stubFetch(fakeResponse(fakeReader([]), { status: 500 }));

    await expect(fetchAsFile("/x.bin?token=tok", "x.bin", window)).rejects.toThrow(
      "/x.bin?token=tok: HTTP 500",
    );
  });

  it("throws a clear error when the response has no body", async () => {
    const response = {
      ok: true,
      status: 200,
      headers: { get: () => null },
      body: null,
    } as unknown as Response;
    stubFetch(response);

    await expect(fetchAsFile("/x.bin", "x.bin", window)).rejects.toThrow(/no body/i);
  });

  it("throws when the received size does not match Content-Length", async () => {
    stubFetch(fakeResponse(fakeReader([bytes("short")]), { contentLength: 999 }));

    await expect(fetchAsFile("/x.bin", "x.bin", window)).rejects.toThrow(
      /expected 999 bytes.*received 5 bytes/i,
    );
  });

  it("rejects with an AbortError and cancels the reader when aborted", async () => {
    let resolveRead: (result: { done: boolean; value?: Uint8Array }) => void = () => {};
    const pendingRead = new Promise<{ done: boolean; value?: Uint8Array }>((resolve) => {
      resolveRead = resolve;
    });
    const reader: FakeReader = {
      read: vi.fn(() => pendingRead),
      cancel: vi.fn(async () => {
        resolveRead({ done: true, value: undefined });
      }),
      releaseLock: vi.fn(),
    };
    stubFetch(fakeResponse(reader, { contentLength: 10 }));
    const controller = new AbortController();

    const promise = fetchAsFile("/x.bin", "x.bin", window, { signal: controller.signal });
    // Let the fetch resolve and the first read start, then abort.
    await vi.waitFor(() => expect(reader.read).toHaveBeenCalled());
    controller.abort();

    await expect(promise).rejects.toMatchObject({ name: "AbortError" });
    expect(reader.cancel).toHaveBeenCalled();
  });
});
