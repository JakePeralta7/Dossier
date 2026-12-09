import { ApiError, errorMessage } from './errors';

export interface UploadRequest {
  /** Same-origin API path; never a host path. */
  path: string;
  form: FormData;
  method?: 'POST' | 'PATCH';
  /** Upload percentage (0–100), fired only when the browser reports a total. */
  onProgress?: (percent: number) => void;
  /** Cancels the request; the promise rejects with an `AbortError`. */
  signal?: AbortSignal;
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
 * Send one multipart form with `XMLHttpRequest` so the browser reports upload
 * progress (`fetch` cannot). A non-2xx response rejects with `ApiError` built
 * from the same `ErrorOut` envelope the fetch client uses.
 */
export function uploadForm<T>({
  path,
  form,
  method = 'POST',
  onProgress,
  signal,
}: UploadRequest): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Upload cancelled', 'AbortError'));
      return;
    }

    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    signal?.addEventListener('abort', abort, { once: true });
    const cleanup = () => signal?.removeEventListener('abort', abort);

    xhr.open(method, path);
    xhr.setRequestHeader('Accept', 'application/json');
    if (xhr.upload && onProgress) {
      xhr.upload.onprogress = (event) => {
        if (!event.lengthComputable || event.total <= 0) return;
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      };
    }
    xhr.onload = () => {
      cleanup();
      const body = parseResponse(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as T);
        return;
      }
      reject(
        new ApiError(
          xhr.status,
          errorMessage(body, `Upload failed (${xhr.status})`),
          body,
        ),
      );
    };
    xhr.onerror = () => {
      cleanup();
      reject(new ApiError(0, 'The upload failed: network error.', null));
    };
    xhr.onabort = () => {
      cleanup();
      reject(new DOMException('Upload cancelled', 'AbortError'));
    };

    xhr.send(form);
  });
}
