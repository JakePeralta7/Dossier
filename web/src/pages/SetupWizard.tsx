import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Alert,
  Breadcrumbs,
  Button,
  CheckboxField,
  CompletionPanel,
  ErrorSummary,
  type ErrorSummaryItem,
  FirstRunShell,
  FormField,
  PageLayout,
  SelectField,
  SetupStep,
} from "@ui";
import { Cog } from "lucide-react";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { api, type SetupS3Input } from "../api/client";
import { ApiError } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { S3AddressingStyle, SetupStatus } from "../api/types";
import {
  errorText,
  MODELS_POLL_MS,
  ModelsProgress,
  modelsErrorText,
  modelsStateOf,
} from "./settingsShared";

const S3_ERROR_TEXT: Record<string, string> = {
  unreachable: "The endpoint could not be reached. Check the URL, port and network.",
  bucket_not_found: "The bucket was not found at this endpoint.",
  access_denied: "The endpoint rejected the credentials.",
  invalid_request: "The endpoint rejected the request. Check the addressing style and region.",
  not_configured: "Endpoint, bucket and both keys are required before a test can run.",
};

const SETUP_TOKEN_FIELD_ID = "setup-token";

/** A setup POST failure presented in the error summary; `fieldId` links the
 * summary item (and the inline field error) to the input it describes. */
interface SetupFormError {
  message: string;
  fieldId?: string;
}

/**
 * Map a setup POST rejection to summary copy. A token rejection (the backend's
 * "invalid setup token" 403 - as opposed to the loopback-host 403, which stays
 * form-level) names the host-side recovery: check the API logs for this boot's
 * `setup_token=` line. The token is per-boot and in memory only, so after the
 * attempt budget invalidates it (or simply to get a fresh one), restarting
 * the API mints and logs a new token.
 */
function setupPostError(err: unknown, fallback: string): SetupFormError {
  if (err instanceof ApiError && err.status === 403 && /invalid setup token/i.test(err.message)) {
    return {
      message:
        "That setup token isn't valid. Check the API logs (docker compose logs api) for this boot's setup_token= line and try again — if too many attempts invalidated it, restart the API to mint a new one.",
      fieldId: SETUP_TOKEN_FIELD_ID,
    };
  }
  return { message: errorText(err, fallback) };
}

export function SetupWizard({ status }: { status: SetupStatus }) {
  const [endpoint, setEndpoint] = useState(status.s3_endpoint_url ?? "");
  const [bucket, setBucket] = useState(status.s3_bucket ?? "");
  const [region, setRegion] = useState(status.s3_region ?? "us-east-1");
  const [addressing, setAddressing] = useState<S3AddressingStyle>(
    (status.s3_addressing_style as S3AddressingStyle | null) ?? "path",
  );
  const [accessKey, setAccessKey] = useState("");
  const [secretKey, setSecretKey] = useState("");
  const [setupToken, setSetupToken] = useState("");
  const [force, setForce] = useState(false);
  const [testing, setTesting] = useState(false);
  const [completing, setCompleting] = useState(false);
  const [testMessage, setTestMessage] = useState<string | null>(null);
  const [formError, setFormError] = useState<SetupFormError | null>(null);
  const [done, setDone] = useState(false);
  const [liveStatus, setLiveStatus] = useState<SetupStatus>(status);
  const [polling, setPolling] = useState(modelsStateOf(status) === "downloading");
  const completionHeadingRef = useRef<HTMLHeadingElement>(null);
  const completingRef = useRef(false);
  const latestStatusRef = useRef<SetupStatus>(status);
  const lastAttemptRef = useRef<{ input: SetupS3Input; token: string } | null>(null);

  const baseInput = (): Omit<SetupS3Input, "force"> => ({
    s3_endpoint_url: endpoint.trim(),
    s3_bucket: bucket.trim(),
    s3_region: region.trim() || "us-east-1",
    s3_addressing_style: addressing,
    s3_access_key: accessKey,
    s3_secret_key: secretKey,
  });

  const input = (): SetupS3Input => ({ ...baseInput(), force });

  const testMut = useMutation({
    mutationFn: (vars: { input: Omit<SetupS3Input, "force">; token: string }) =>
      api.testS3Setup(vars.input, vars.token),
  });
  const completeMut = useMutation({
    mutationFn: (vars: { input: SetupS3Input; token: string }) =>
      api.completeSetup(vars.input, vars.token),
  });
  const pollQuery = useQuery({
    queryKey: QUERY_KEYS.setup.status(),
    queryFn: ({ signal }) => api.setupStatus(signal),
    enabled: polling && !done,
    refetchInterval: polling && !done ? MODELS_POLL_MS : false,
    retry: false,
  });

  const testConnection = async () => {
    setTesting(true);
    setFormError(null);
    setTestMessage(null);
    try {
      const result = await testMut.mutateAsync({ input: baseInput(), token: setupToken.trim() });
      if (result.ok) {
        setTestMessage("Connection succeeded: the bucket answered a read-only check.");
      } else {
        const code = result.error_code ?? "unreachable";
        setFormError({ message: S3_ERROR_TEXT[code] ?? "The connection test failed." });
      }
    } catch (err) {
      setFormError(setupPostError(err, "The connection test could not run."));
    } finally {
      setTesting(false);
    }
  };

  // Poll while a completion attempt is in flight (or a download was already
  // running when the page loaded). The polled status is the source of truth
  // for model progress, failure and completion; the long-running
  // completeSetup promise alone is not. The poll is the shared setup-status
  // query with a 2s refetchInterval while active.
  useEffect(() => {
    const next = pollQuery.data;
    if (next) {
      latestStatusRef.current = next;
      setLiveStatus(next);
      if (next.setup_complete) {
        setDone(true);
        setPolling(false);
      } else if (next.models_state === "failed") {
        setPolling(false);
      } else if (
        (next.models_state === "not_started" || next.models_state === "partial") &&
        !completingRef.current
      ) {
        setPolling(false);
      }
    } else if (pollQuery.error instanceof ApiError && pollQuery.error.status === 404) {
      // /setup/* locks out (404) once setup completes.
      setDone(true);
      setPolling(false);
    }
    // Transient poll failures keep polling (refetchInterval continues).
  }, [pollQuery.data, pollQuery.error]);

  const submitComplete = async (attemptInput: SetupS3Input, attemptToken: string) => {
    lastAttemptRef.current = { input: attemptInput, token: attemptToken };
    completingRef.current = true;
    setCompleting(true);
    setPolling(true);
    setFormError(null);
    setTestMessage(null);
    try {
      const result = await completeMut.mutateAsync({ input: attemptInput, token: attemptToken });
      latestStatusRef.current = result;
      setLiveStatus(result);
      if (result.models_state === "failed") {
        setPolling(false);
      } else if (result.models_state !== "downloading") {
        // A resolved completion (the backend ran the download inline) is a
        // done signal, but not the only one: polling above also drives it.
        setDone(true);
        setPolling(false);
      }
      // If the returned status is still downloading, keep polling: the
      // polled status decides the outcome.
    } catch (err) {
      // Prefer the polled state: if it already reports a failed download,
      // its friendly error (with Retry) is shown instead of this rejection.
      // If polling has not reported failure yet, surface the direct error
      // until the next poll; polling continues to a terminal state below.
      if (latestStatusRef.current.models_state !== "failed") {
        setFormError(setupPostError(err, "Setup could not be completed."));
      }
    } finally {
      completingRef.current = false;
      setCompleting(false);
    }
  };

  const complete = async (event: FormEvent) => {
    event.preventDefault();
    await submitComplete(input(), setupToken.trim());
  };

  const retryComplete = () => {
    const last = lastAttemptRef.current;
    void submitComplete(last?.input ?? input(), last?.token ?? setupToken.trim());
  };

  // Move focus to the completion heading when the wizard transitions to the
  // completion panel (the panel heading carries tabIndex={-1} for this).
  useEffect(() => {
    if (done) completionHeadingRef.current?.focus();
  }, [done]);

  const modelsState = modelsStateOf(liveStatus);
  const isDownloading = modelsState === "downloading";
  const formDisabled = completing || isDownloading;
  const modelsFailed = modelsState === "failed";
  const modelsError = modelsFailed ? modelsErrorText(liveStatus) : null;

  // ErrorSummary stays mounted from the first render (error-free) so its
  // empty-to-non-empty transition on a failed setup POST moves focus to the
  // summary. A polled model-download failure keeps its own alert (with
  // Retry) and suppresses the summary, as before.
  const summaryErrors: ErrorSummaryItem[] =
    formError && !modelsError
      ? [
          formError.fieldId
            ? { fieldId: formError.fieldId, message: formError.message }
            : { message: formError.message },
        ]
      : [];
  const tokenError = formError?.fieldId === SETUP_TOKEN_FIELD_ID ? formError.message : undefined;

  if (done) {
    return (
      <PageLayout
        title="Settings"
        subtitle="Object storage is configured"
        breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }, { label: "Setup complete" }]} />}
        icon={<Cog className="text-fg-muted" size={22} />}
      >
        <FirstRunShell appName="Dossier" title="Setup complete" variant="embedded">
          <CompletionPanel
            ref={completionHeadingRef}
            title="Object storage is configured"
            summaryItems={[
              { label: "Endpoint", value: liveStatus.s3_endpoint_url ?? "not configured" },
              { label: "Bucket", value: liveStatus.s3_bucket ?? "not configured" },
              { label: "Region", value: liveStatus.s3_region ?? "not configured" },
              { label: "Access key", value: "stored on the config volume", masked: true },
              { label: "Secret key", value: "stored on the config volume", masked: true },
            ]}
            ctaLabel="Open Dossier"
            onCta={() => {
              window.location.assign("/");
            }}
          />
        </FirstRunShell>
      </PageLayout>
    );
  }

  return (
    <PageLayout
      title="Settings"
      subtitle="Configure the S3 object store to finish installing Dossier"
      breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }, { label: "First-run setup" }]} />}
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      <FirstRunShell
        appName="Dossier"
        title="First-run setup"
        variant="embedded"
        errorRegion={<ErrorSummary errors={summaryErrors} documentTitle="First-run setup" />}
      >
        <SetupStep
          heading="S3 object storage"
          intro={
            <>
              Completion saves these values and downloads the model artifacts. Dossier stores media
              and model artifacts in an external S3 bucket. Enter the endpoint and credentials
              below; the keys are written to the config volume with restrictive file permissions and
              are never sent back by the API. Retrieve the one-time setup token for this API boot on
              the host with <code className="text-xs">docker compose logs api</code> and look for{" "}
              <code className="text-xs">setup_token=</code> (restarting the API mints a new one),
              and open this page from <code className="text-xs">localhost</code> (or an SSH tunnel)
              while setup is pending.
            </>
          }
        >
          {modelsError ? (
            <div className="mb-4">
              <Alert variant="error" role="alert">
                {modelsError}
                <div className="mt-3">
                  <Button type="button" variant="secondary" onClick={retryComplete}>
                    Retry
                  </Button>
                </div>
              </Alert>
            </div>
          ) : null}
          {testMessage ? (
            <div className="mb-4">
              <Alert variant="success" role="status">
                {testMessage}
              </Alert>
            </div>
          ) : null}
          {formDisabled ? (
            <div className="mb-4">
              <Alert variant="warn" role="status">
                <ModelsProgress status={liveStatus} />
              </Alert>
            </div>
          ) : null}
          <form onSubmit={(event) => void complete(event)}>
            <fieldset disabled={formDisabled} className="min-w-0 space-y-4">
              <FormField
                id="setup-endpoint"
                label="Endpoint URL"
                value={endpoint}
                onChange={setEndpoint}
                placeholder="s3.example.test:9000 or https://s3.example.test:9000"
                required
                disabled={formDisabled}
                autoComplete="off"
                hint="External S3-compatible endpoint (http or https; a bare host:port defaults to http)."
              />
              <FormField
                id="setup-bucket"
                label="Bucket"
                value={bucket}
                onChange={setBucket}
                placeholder="media-bucket"
                required
                disabled={formDisabled}
                autoComplete="off"
              />
              <div className="grid gap-4 sm:grid-cols-2">
                <FormField
                  id="setup-region"
                  label="Region"
                  value={region}
                  onChange={setRegion}
                  placeholder="us-east-1"
                  disabled={formDisabled}
                  autoComplete="off"
                />
                <SelectField
                  id="setup-addressing"
                  label="Addressing style"
                  value={addressing}
                  disabled={formDisabled}
                  onChange={(value) => setAddressing(value as S3AddressingStyle)}
                  options={[
                    { value: "path", label: "Path style" },
                    { value: "virtual", label: "Virtual-hosted style" },
                    { value: "auto", label: "Automatic" },
                  ]}
                />
              </div>
              <FormField
                id="setup-access-key"
                label="Access key"
                type="password"
                value={accessKey}
                onChange={setAccessKey}
                disabled={formDisabled}
                autoComplete="off"
                hint={
                  status.access_key_present
                    ? "A stored access key is already on the config volume. Leave blank to keep it."
                    : undefined
                }
              />
              <FormField
                id="setup-secret-key"
                label="Secret key"
                type="password"
                value={secretKey}
                onChange={setSecretKey}
                disabled={formDisabled}
                autoComplete="off"
                hint={
                  status.secret_key_present
                    ? "A stored secret key is already on the config volume. Leave blank to keep it."
                    : undefined
                }
              />
              <FormField
                id="setup-token"
                label="Setup token"
                type="password"
                value={setupToken}
                onChange={setSetupToken}
                required
                disabled={formDisabled}
                autoComplete="off"
                hint="One-time for this API boot; invalidated after setup."
                error={tokenError}
              />
              <CheckboxField
                id="setup-force"
                label="Save anyway without a successful connection test"
                checked={force}
                onChange={setForce}
                hint="Skips the connection test when completing setup. Models must still download to finish."
              />
              <div className="flex flex-wrap items-center justify-end gap-3 pt-2">
                <Button
                  type="button"
                  variant="secondary"
                  onClick={() => void testConnection()}
                  loading={testing}
                  disabled={testing || formDisabled}
                >
                  Test connection
                </Button>
                <Button type="submit" loading={completing} disabled={testing || formDisabled}>
                  Complete setup
                </Button>
              </div>
            </fieldset>
          </form>
        </SetupStep>
      </FirstRunShell>
    </PageLayout>
  );
}
