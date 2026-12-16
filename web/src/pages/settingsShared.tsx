import { Meter } from "@ui";
import type { ModelsState, SetupStatus } from "../api/types";

export function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

export const MODELS_POLL_MS = 2000;

/** DOM id for one setting control (also the ErrorSummary link target). */
export function settingInputId(key: string): string {
  return `setting-${key}`;
}

const S3_ERROR_TEXT: Record<string, string> = {
  unreachable: "The endpoint could not be reached. Check the URL, port and network.",
  bucket_not_found: "The bucket was not found at this endpoint.",
  access_denied: "The endpoint rejected the credentials.",
  invalid_request: "The endpoint rejected the request. Check the addressing style and region.",
  not_configured: "Endpoint, bucket and both keys are required before a test can run.",
};

/** Operator wording for a structured S3 probe error code. */
export function s3ErrorText(code: string | null | undefined): string {
  return S3_ERROR_TEXT[code ?? ""] ?? "The connection test failed.";
}

const MODELS_ERROR_TEXT: Record<string, string> = {
  download_failed:
    "Downloading the model artifacts failed. Check the server logs and network connection, then retry.",
  upload_failed:
    "Uploading the model artifacts to the bucket failed. Check the S3 credentials and bucket permissions, then retry.",
  verify_failed:
    "Verifying the uploaded model artifacts failed. Check the bucket contents, then retry.",
  not_configured:
    "Object storage is not configured, so the model artifacts cannot be downloaded. Check the S3 settings, then retry.",
};

export function modelsStateOf(status: SetupStatus | null): ModelsState {
  return status?.models_state ?? "not_started";
}

export function modelsErrorText(status: SetupStatus): string {
  const code = status.models_error_code ?? "";
  return (
    MODELS_ERROR_TEXT[code] ??
    "Downloading the model artifacts failed. Check the server and bucket, then retry."
  );
}

export function ModelsProgress({ status }: { status: SetupStatus }) {
  const total = status.models_total ?? 0;
  const done = status.models_done ?? 0;
  const current = status.models_current;
  return (
    <div className="space-y-2">
      <p className="text-sm text-fg-muted" role="status">
        Downloading model artifacts…
        {total > 0 ? ` ${done} of ${total} downloaded.` : ""}
        {current ? ` Current: ${current}` : ""}
      </p>
      {total > 0 ? (
        <Meter label="Model download progress" value={done} max={total} showValue />
      ) : null}
    </div>
  );
}
