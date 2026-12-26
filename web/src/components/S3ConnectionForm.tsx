import { Alert, Button } from "@ui";
import { useState } from "react";
import { errorText } from "../api/errors";
import type { S3ConnectionTest } from "../api/types";

/** The one success wording every S3 connection form shows. */
export const S3_CONNECTION_OK_TEXT = "Connection succeeded: the bucket answered a read-only check.";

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

export interface S3ConnectionFormProps {
  /** Probe the current draft values; resolves with the API's structured result. */
  probe: () => Promise<S3ConnectionTest>;
  /**
   * Handle a rejected probe at page level (for example, map a setup-token 403
   * into the page's error summary). Return true when handled; the form then
   * shows no local failure alert.
   */
  onProbeError?: (error: unknown) => boolean;
  /** Disable the test while the page runs a longer action. */
  disabled?: boolean;
}

/**
 * The shared S3 connection test: one button, one success wording and one
 * error-code mapping for the setup wizard and the settings page.
 */
export function S3ConnectionForm({ probe, onProbeError, disabled = false }: S3ConnectionFormProps) {
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<S3ConnectionTest | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const run = async () => {
    setResult(null);
    setFailure(null);
    setPending(true);
    try {
      setResult(await probe());
    } catch (error) {
      if (!onProbeError?.(error)) {
        setFailure(errorText(error, "The connection test could not run."));
      }
    } finally {
      setPending(false);
    }
  };

  return (
    <div className="space-y-2 border-t border-border pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <h4 className="text-sm font-medium text-fg">Test connection</h4>
          <p className="text-xs text-fg-faint">
            Probes the values above (stored secrets are used when the secret fields are blank).
            Nothing is saved.
          </p>
        </div>
        <Button
          type="button"
          variant="secondary"
          onClick={() => void run()}
          loading={pending}
          disabled={pending || disabled}
        >
          Test connection
        </Button>
      </div>
      {result?.ok === true ? (
        <Alert variant="success" role="status">
          {S3_CONNECTION_OK_TEXT}
        </Alert>
      ) : null}
      {result?.ok === false ? (
        <Alert variant="error" role="alert">
          {s3ErrorText(result.error_code)}
        </Alert>
      ) : null}
      {failure ? (
        <Alert variant="error" role="alert">
          {failure}
        </Alert>
      ) : null}
    </div>
  );
}
