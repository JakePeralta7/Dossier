import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  CompletionPanel,
  ErrorSummary,
  type ErrorSummaryItem,
  FirstRunShell,
  FormField,
  Loading,
  Meter,
  PageLayout,
  SelectField,
  SetupStep,
} from "@ui";
import { Cog } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api, type SetupS3Input } from "../api/client";
import { ApiError } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { ModelsState, OperatorSettings, S3AddressingStyle, SetupStatus } from "../api/types";
import { formatBytes } from "../features/resources/kinds";

interface SettingRow {
  label: string;
  value: string;
  hint?: string;
}

function SettingTable({ rows }: { rows: SettingRow[] }) {
  return (
    <dl className="divide-y divide-border">
      {rows.map((row) => (
        <div key={row.label} className="grid gap-1 py-3 sm:grid-cols-[12rem_1fr] sm:gap-4">
          <dt className="text-sm font-medium text-fg">{row.label}</dt>
          <dd>
            <code className="rounded bg-bg-muted px-1.5 py-0.5 text-xs text-fg">{row.value}</code>
            {row.hint ? <p className="mt-1 text-xs text-fg-subtle">{row.hint}</p> : null}
          </dd>
        </div>
      ))}
    </dl>
  );
}

const S3_ERROR_TEXT: Record<string, string> = {
  unreachable: "The endpoint could not be reached. Check the URL, port and network.",
  bucket_not_found: "The bucket was not found at this endpoint.",
  access_denied: "The endpoint rejected the credentials.",
  invalid_request: "The endpoint rejected the request. Check the addressing style and region.",
  not_configured: "Endpoint, bucket and both keys are required before a test can run.",
};

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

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

const MODELS_POLL_MS = 2000;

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

function modelsStateOf(status: SetupStatus | null): ModelsState {
  return status?.models_state ?? "not_started";
}

function modelsErrorText(status: SetupStatus): string {
  const code = status.models_error_code ?? "";
  return (
    MODELS_ERROR_TEXT[code] ??
    "Downloading the model artifacts failed. Check the server and bucket, then retry."
  );
}

function ModelsProgress({ status }: { status: SetupStatus }) {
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

function SetupWizard({ status }: { status: SetupStatus }) {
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

function ModelArtifacts({
  status,
  onStatus,
}: {
  status: SetupStatus;
  onStatus: (next: SetupStatus) => void;
}) {
  const queryClient = useQueryClient();
  const [requesting, setRequesting] = useState(false);
  const [polling, setPolling] = useState(false);
  const [directError, setDirectError] = useState<string | null>(null);
  const requestingRef = useRef(false);
  const latestRef = useRef<SetupStatus>(status);
  const downloadMut = useMutation({ mutationFn: () => api.downloadModels() });

  const modelsState = modelsStateOf(status);
  const downloading = modelsState === "downloading" || requesting;
  const complete = modelsState === "complete";
  const partial = modelsState === "partial";
  const failed = modelsState === "failed";
  const shouldPoll = polling || modelsState === "downloading";
  const errorToShow = failed ? modelsErrorText(status) : directError;
  const artifactCount =
    (status.models_total ?? 0) > 0 ? status.models_total : (status.models_done ?? 0);

  const pollQuery = useQuery({
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: ({ signal }) => api.s3Settings(signal),
    enabled: shouldPoll,
    refetchInterval: shouldPoll ? MODELS_POLL_MS : false,
  });
  const syncedRef = useRef<SetupStatus | null>(null);
  useEffect(() => {
    const next = pollQuery.data;
    if (!next || syncedRef.current === next) return;
    syncedRef.current = next;
    latestRef.current = next;
    onStatus(next);
    if (
      next.models_state === "complete" ||
      next.models_state === "failed" ||
      next.models_state === "partial"
    ) {
      setPolling(false);
    } else if (next.models_state === "not_started" && !requestingRef.current) {
      setPolling(false);
    }
  }, [pollQuery.data, onStatus]);

  const startDownload = async () => {
    requestingRef.current = true;
    setRequesting(true);
    setPolling(true);
    setDirectError(null);
    try {
      const result = await downloadMut.mutateAsync();
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), result);
      latestRef.current = result;
      onStatus(result);
      if (
        result.models_state === "complete" ||
        result.models_state === "failed" ||
        result.models_state === "partial"
      ) {
        setPolling(false);
      }
      // Otherwise keep polling s3Settings() until a terminal state.
    } catch (err) {
      // Prefer the polled state: if it already reports failure, its friendly
      // error is shown instead of this rejection.
      if (latestRef.current.models_state !== "failed") {
        setDirectError(errorText(err, "The model download could not be started."));
      }
    } finally {
      requestingRef.current = false;
      setRequesting(false);
    }
  };

  return (
    <div className="mt-4 space-y-3 border-t border-border pt-4">
      <h3 className="text-sm font-medium text-fg">Model artifacts</h3>
      {complete && !downloading ? (
        <p className="text-sm text-fg-muted">{artifactCount} artifacts in bucket</p>
      ) : null}
      {partial && !downloading ? (
        <p className="text-sm text-fg-muted">
          {status.models_done ?? 0} of {status.models_total ?? 0} artifacts in bucket
        </p>
      ) : null}
      {modelsState === "not_started" && !downloading && !directError ? (
        <p className="text-sm text-fg-muted">No model artifacts detected in the bucket yet.</p>
      ) : null}
      {downloading ? <ModelsProgress status={status} /> : null}
      {errorToShow ? (
        <Alert variant="error" role="alert">
          {errorToShow}
        </Alert>
      ) : null}
      {!downloading && !complete ? (
        <div>
          <Button type="button" onClick={() => void startDownload()} loading={requesting}>
            {failed ? "Retry download models" : "Download models"}
          </Button>
        </div>
      ) : null}
    </div>
  );
}

function s3Rows(status: SetupStatus | null): SettingRow[] {
  const present = (value: boolean) => (value ? "stored on the config volume" : "not stored");
  return [
    {
      label: "Endpoint",
      value: status?.s3_endpoint_url ?? "not configured",
    },
    { label: "Bucket", value: status?.s3_bucket ?? "not configured" },
    { label: "Region", value: status?.s3_region ?? "not configured" },
    { label: "Addressing style", value: status?.s3_addressing_style ?? "not configured" },
    { label: "Access key", value: present(status?.access_key_present ?? false) },
    { label: "Secret key", value: present(status?.secret_key_present ?? false) },
  ];
}

const OPERATOR_HINT = "Set via DOSSIER_* environment variables; restart workers to apply.";

function onOff(value: boolean): string {
  return value ? "on" : "off";
}

function OperatorCard({
  title,
  description,
  rows,
}: {
  title: string;
  description?: string;
  rows: SettingRow[];
}) {
  return (
    <Card variant="bordered">
      <CardHeader title={title} description={description} />
      <CardBody>
        <SettingTable rows={rows} />
      </CardBody>
    </Card>
  );
}

function languageRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "ASR backend", value: facts.asr_backend },
    {
      label: "ASR language",
      value: facts.asr_language ?? "auto",
      hint: facts.asr_language ? undefined : "Detected per episode when auto",
    },
  ];
}

function thresholdRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "Voice floor", value: String(facts.voice_floor) },
    { label: "Voice margin", value: String(facts.voice_margin) },
    { label: "Face floor", value: String(facts.face_floor) },
    { label: "Face margin", value: String(facts.face_margin) },
  ];
}

function backendRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "Face detector", value: facts.face_backend },
    { label: "Diarizer", value: facts.diarizer_backend },
    { label: "Active speaker (ASD)", value: facts.asd_backend },
    { label: "Voice embeddings", value: facts.voice_backend },
    { label: "Face embeddings", value: facts.face_embed_backend ?? "not configured" },
    { label: "Voice activity (VAD)", value: facts.vad_backend },
    { label: "ASD included", value: onOff(facts.include_asd) },
    { label: "ASD aggregation", value: facts.asd_aggregation },
    { label: "ASD smoothing frames", value: String(facts.asd_smoothing_frames) },
    { label: "ASD competition", value: onOff(facts.asd_competition) },
    { label: "ASD tracked crops", value: onOff(facts.asd_tracked_crops) },
    { label: "Voice window", value: `${facts.voice_window_s}s` },
    { label: "Voice minimum window", value: `${facts.voice_min_window_s}s` },
    { label: "Voice maximum windows", value: String(facts.voice_max_windows) },
  ];
}

function pathLimitRows(facts: OperatorSettings): SettingRow[] {
  return [
    {
      label: "Upload size cap",
      value: formatBytes(facts.upload_max_bytes),
    },
    { label: "Upload file cap", value: String(facts.upload_max_files) },
    { label: "Queues", value: facts.queue_names },
  ];
}

export function SettingsPage() {
  const queryClient = useQueryClient();
  const setupQuery = useQuery({
    queryKey: QUERY_KEYS.setup.status(),
    queryFn: ({ signal }) => api.setupStatus(signal),
    retry: false,
  });
  const setup404 = setupQuery.error instanceof ApiError && setupQuery.error.status === 404;
  const needsS3 = setupQuery.data?.setup_complete === true || setup404;
  const s3Query = useQuery({
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: ({ signal }) => api.s3Settings(signal),
    enabled: needsS3,
    retry: false,
  });
  const status: SetupStatus | null = needsS3 ? (s3Query.data ?? null) : (setupQuery.data ?? null);
  const loading = setupQuery.isPending || (needsS3 && s3Query.isPending);
  const loadError: string | null =
    setupQuery.error && !setup404
      ? errorText(setupQuery.error, "Could not load setup status.")
      : s3Query.error
        ? errorText(s3Query.error, "Could not load storage settings.")
        : null;
  const setStatus = useCallback(
    (next: SetupStatus) => {
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), next);
    },
    [queryClient],
  );

  // Operator facts load independently of the S3 facts above: a failure here
  // surfaces as its own inline error and never blanks the S3 card. Gate on a
  // loaded, setup-complete status: when the initial load failed (status is
  // null) the operator fetch must not fire a second, stacked alert.
  const showOperator = !loading && status?.setup_complete === true;
  const operatorQuery = useQuery({
    queryKey: QUERY_KEYS.setup.operator(),
    queryFn: ({ signal }) => api.operatorSettings(signal),
    enabled: showOperator,
    retry: false,
  });
  const operator: OperatorSettings | null = operatorQuery.data ?? null;
  const operatorError: string | null = operatorQuery.error
    ? errorText(operatorQuery.error, "Could not load operator settings.")
    : null;

  if (loading) {
    return (
      <PageLayout
        title="Settings"
        subtitle="Object storage (S3)"
        breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }]} />}
        icon={<Cog className="text-fg-muted" size={22} />}
      >
        <Loading label="Loading settings…" />
      </PageLayout>
    );
  }

  if (status && !status.setup_complete) {
    return <SetupWizard status={status} />;
  }

  return (
    <PageLayout
      title="Settings"
      subtitle="Object storage and read-only operator settings"
      breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }]} />}
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      {loadError ? (
        <div className="mb-4">
          <Alert variant="error" role="alert">
            {loadError}
          </Alert>
        </div>
      ) : null}

      <div className="mb-4">
        <Alert variant="warn" role="status">
          Storage credentials are rotated host-side only: replace the files under{" "}
          <code className="text-xs">/config/secrets/</code>, then restart workers — also after a
          first-run setup if workers were already running.
        </Alert>
      </div>

      <div>
        <Card variant="bordered">
          <CardHeader
            title="Object storage (S3)"
            description="Configured by the first-run wizard; credential values are never shown."
          />
          <CardBody>
            <SettingTable rows={s3Rows(status)} />
            {status ? <ModelArtifacts status={status} onStatus={setStatus} /> : null}
          </CardBody>
        </Card>
      </div>

      {operatorError ? (
        <div className="mt-4">
          <Alert variant="error" role="alert">
            {operatorError}
          </Alert>
        </div>
      ) : null}

      {operator ? (
        <div className="mt-4 space-y-4">
          <p className="text-xs text-fg-subtle">{OPERATOR_HINT}</p>
          <OperatorCard title="Language & speech" rows={languageRows(operator)} />
          <OperatorCard
            title="Matching thresholds"
            description="Calibrated model thresholds, when present, override these settings and are shown in Identity review."
            rows={thresholdRows(operator)}
          />
          <OperatorCard title="Backends" rows={backendRows(operator)} />
          <OperatorCard
            title="Limits & queues"
            description="Upload caps and worker queues."
            rows={pathLimitRows(operator)}
          />
        </div>
      ) : null}
    </PageLayout>
  );
}
