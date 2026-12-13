// Streamed file download for the FilmCraft editor host.
//
// Upstream's `importUrl` assembles the whole HTTP response with
// `resp.blob()` before registering the file, which fails on
// multi-hundred-MB proxies in Chrome. The host instead reads
// `response.body` progressively here, coalesces chunks into 8 MiB Blob
// parts (so JS buffers are released as each part wraps, whatever the file
// size), builds a `File` in the iframe realm, and hands it to upstream's
// `importFiles`. The caller has already appended the capability token to
// `url`; thrown messages include that URL, so callers must scrub tokens
// before showing them.

const PART_BYTES = 8 * 1024 * 1024;

export interface FetchAsFileOptions {
  /** Called as chunks arrive with (receivedBytes, totalBytes | null). */
  onProgress?: (receivedBytes: number, totalBytes: number | null) => void;
  /** Aborts the fetch and cancels the body reader. */
  signal?: AbortSignal;
}

function abortError(signal?: AbortSignal): Error {
  const reason = signal?.reason as unknown;
  if (reason instanceof Error) return reason;
  // `signal.reason` is normally a DOMException named AbortError, which
  // is not an `Error` in every realm; normalize it to one.
  return Object.assign(new Error("The operation was aborted."), { name: "AbortError" });
}

function totalBytesOf(response: Response): number | null {
  const raw =
    response.headers?.get?.("Content-Length") ?? response.headers?.get?.("content-length");
  if (raw == null) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

function asBytes(value: Uint8Array | ArrayBuffer): Uint8Array {
  return ArrayBuffer.isView(value)
    ? new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
    : new Uint8Array(value);
}

/**
 * Fetch `url` as a streamed `File` named `name`, built with
 * `frameWindow.File` when available (the iframe realm, so upstream's
 * wasm-bindgen accepts it) and the parent-realm `File` otherwise.
 */
export async function fetchAsFile(
  url: string,
  name: string,
  frameWindow: Window | null | undefined,
  opts: FetchAsFileOptions = {},
): Promise<File> {
  const { onProgress, signal } = opts;
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`${url}: HTTP ${response.status}`);
  }
  if (!response.body) {
    throw new Error(`${url}: response had no body`);
  }
  const expectedTotal = totalBytesOf(response);
  const reader = response.body.getReader();

  const parts: Blob[] = [];
  let pending: Uint8Array[] = [];
  let pendingBytes = 0;
  let receivedBytes = 0;

  const flushPending = (): void => {
    if (pendingBytes === 0) return;
    const merged = new Uint8Array(pendingBytes);
    let offset = 0;
    for (const chunk of pending) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    parts.push(new Blob([merged]));
    pending = [];
    pendingBytes = 0;
  };

  const onAbort = (): void => {
    // Cancelling resolves a pending read as done; the loop below checks
    // the signal and turns that into an AbortError instead of a
    // truncated file.
    void reader.cancel(signal?.reason).catch(() => {});
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    for (;;) {
      if (signal?.aborted) throw abortError(signal);
      const { done, value } = await reader.read();
      if (signal?.aborted) throw abortError(signal);
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      const chunk = asBytes(value);
      pending.push(chunk);
      pendingBytes += chunk.byteLength;
      receivedBytes += chunk.byteLength;
      onProgress?.(receivedBytes, expectedTotal);
      if (pendingBytes >= PART_BYTES) flushPending();
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    try {
      reader.releaseLock();
    } catch {
      // Releasing an already-released lock is harmless to ignore.
    }
  }

  if (signal?.aborted) throw abortError(signal);
  if (expectedTotal !== null && receivedBytes !== expectedTotal) {
    throw new Error(`${url}: expected ${expectedTotal} bytes, received ${receivedBytes} bytes`);
  }
  flushPending();

  const frameFile = (frameWindow as { File?: typeof File } | null | undefined)?.File;
  const FileCtor = typeof frameFile === "function" ? frameFile : globalThis.File;
  if (typeof FileCtor !== "function") {
    throw new Error("File is not available in this browser.");
  }
  return new FileCtor(parts, name);
}
