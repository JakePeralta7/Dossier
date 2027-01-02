import {
  ApiError,
  CSRF_HEADER_NAME,
  isCsrfRejection,
  parseApiErrorBody,
} from "@jakeperalta7/ui-components/lib/http";
import type { ApiPath } from "@jakeperalta7/ui-components/lib/openapi";
import { getCsrfToken, setCsrfToken } from "./csrf";
import { errorMessage } from "./errors";
import type { paths } from "./schema";
import { notifyUnauthorized } from "./unauthorized";

export interface UploadRequest {
  /** Same-origin API path; never a host path. */
  path: ApiPath<paths>;
  form: FormData;
  method?: "POST" | "PATCH";
  /** Upload percentage (0–100), fired only when the browser reports a total. */
  onProgress?: (percent: number) => void;
  /** Cancels the request; the promise rejects with an `AbortError`. */
  signal?: AbortSignal;
}

let csrfRefreshHandler: (() => Promise<string | null>) | null = null;

/** Installs the CSRF refresh used for a one-shot upload retry (wired by the API client). */
export function setUploadCsrfRefreshHandler(handler: (() => Promise<string | null>) | null): void {
  csrfRefreshHandler = handler;
}

function parseResponse(text: string): unknown {
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

/**
 * Starlette rejects a truncated or malformed multipart body with a generic
 * `400 {"detail": "There was an error parsing the body"}`, which reads like a
 * client bug. The usual cause is an interrupted transfer (a rebuild, a closed
 * laptop, a stalled source drive), so say that instead.
 */
function readableUploadError(status: number, message: string): string {
  if (status === 400 && /parsing the body/i.test(message)) {
    return "The upload was interrupted before it finished. Check the connection and try again.";
  }
  return message;
}

/**
 * Send one multipart form with `XMLHttpRequest` so the browser reports upload
 * progress (`fetch` cannot). A non-2xx response rejects with `ApiError` built
 * from the same `ErrorOut` envelope the fetch client uses.
 */
export function uploadForm<T>({
  path,
  form,
  method = "POST",
  onProgress,
  signal,
}: UploadRequest): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Upload cancelled", "AbortError"));
      return;
    }

    let settled = false;
    let attempt = 0;
    let activeXhr: XMLHttpRequest | null = null;

    const cleanup = () => signal?.removeEventListener("abort", onAbort);
    const rejectOnce = (error: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(error);
    };
    const resolveOnce = (value: T) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(value);
    };
    const onAbort = () => {
      if (activeXhr) {
        activeXhr.abort();
      } else {
        rejectOnce(new DOMException("Upload cancelled", "AbortError"));
      }
    };
    signal?.addEventListener("abort", onAbort);

    const sendOnce = () => {
      const xhr = new XMLHttpRequest();
      activeXhr = xhr;
      xhr.open(method, path);
      xhr.setRequestHeader("Accept", "application/problem+json, application/json");
      const csrfToken = getCsrfToken();
      if (csrfToken) {
        xhr.setRequestHeader(CSRF_HEADER_NAME, csrfToken);
      }
      if (xhr.upload && onProgress) {
        xhr.upload.onprogress = (event) => {
          if (!event.lengthComputable || event.total <= 0) return;
          onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
        };
      }
      xhr.onload = () => {
        const body = parseResponse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          resolveOnce(body as T);
          return;
        }
        if (xhr.status === 401) {
          notifyUnauthorized();
        }
        const parsed = parseApiErrorBody(body, { status: xhr.status });
        const apiError = new ApiError({
          status: xhr.status,
          code: parsed.code,
          message: readableUploadError(
            xhr.status,
            errorMessage(body, `Upload failed (${xhr.status})`),
          ),
          title: parsed.title,
          detail: parsed.detail,
          errors: parsed.errors,
          requestId: parsed.requestId,
          body,
        });
        if (attempt === 0 && csrfRefreshHandler && isCsrfRejection(apiError)) {
          attempt += 1;
          activeXhr = null;
          void (async () => {
            if (signal?.aborted) {
              rejectOnce(new DOMException("Upload cancelled", "AbortError"));
              return;
            }
            let refreshed: string | null | undefined;
            try {
              refreshed = await csrfRefreshHandler();
            } catch {
              rejectOnce(apiError);
              return;
            }
            if (!refreshed) {
              rejectOnce(apiError);
              return;
            }
            setCsrfToken(refreshed);
            if (signal?.aborted) {
              rejectOnce(new DOMException("Upload cancelled", "AbortError"));
              return;
            }
            sendOnce();
          })();
          return;
        }
        rejectOnce(apiError);
      };
      xhr.onerror = () => {
        rejectOnce(
          new ApiError({
            status: 0,
            code: "network_error",
            message: "The upload failed: network error.",
          }),
        );
      };
      xhr.onabort = () => {
        rejectOnce(new DOMException("Upload cancelled", "AbortError"));
      };

      xhr.send(form);
    };

    sendOnce();
  });
}
