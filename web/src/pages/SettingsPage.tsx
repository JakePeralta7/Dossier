import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Cog } from 'lucide-react';
import {
  Alert,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  FormField,
  Loading,
  Meter,
  PageLayout,
  SelectField,
} from '@ui';
import { api, type SetupS3Input } from '../api/client';
import { ApiError } from '../api/errors';
import type {
  ModelsState,
  OperatorSettings,
  S3AddressingStyle,
  SetupStatus,
} from '../api/types';
import { formatBytes } from '../features/resources/kinds';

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
  unreachable: 'The endpoint could not be reached. Check the URL, port and network.',
  bucket_not_found: 'The bucket was not found at this endpoint.',
  access_denied: 'The endpoint rejected the credentials.',
  invalid_request: 'The endpoint rejected the request. Check the addressing style and region.',
  not_configured: 'Endpoint, bucket and both keys are required before a test can run.',
};

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

const MODELS_POLL_MS = 2000;

const MODELS_ERROR_TEXT: Record<string, string> = {
  download_failed:
    'Downloading the model artifacts failed. Check the server logs and network connection, then retry.',
  upload_failed:
    'Uploading the model artifacts to the bucket failed. Check the S3 credentials and bucket permissions, then retry.',
  verify_failed:
    'Verifying the uploaded model artifacts failed. Check the bucket contents, then retry.',
  not_configured:
    'Object storage is not configured, so the model artifacts cannot be downloaded. Check the S3 settings, then retry.',
};

function modelsStateOf(status: SetupStatus | null): ModelsState {
  return status?.models_state ?? 'not_started';
}

function modelsErrorText(status: SetupStatus): string {
  const code = status.models_error_code ?? '';
  return (
    MODELS_ERROR_TEXT[code] ??
    'Downloading the model artifacts failed. Check the server and bucket, then retry.'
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
        {total > 0 ? ` ${done} of ${total} downloaded.` : ''}
        {current ? ` Current: ${current}` : ''}
      </p>
      {total > 0 ? (
        <Meter label="Model download progress" value={done} max={total} showValue />
      ) : null}
    </div>
  );
}

function SetupWizard({ status }: { status: SetupStatus }) {
  const [endpoint, setEndpoint] = useState(status.s3_endpoint_url ?? '');
  const [bucket, setBucket] = useState(status.s3_bucket ?? '');
  const [region, setRegion] = useState(status.s3_region ?? 'us-east-1');
  const [addressing, setAddressing] = useState<S3AddressingStyle>(
    (status.s3_addressing_style as S3AddressingStyle | null) ?? 'path',
  );
  const [accessKey, setAccessKey] = useState('');
  const [secretKey, setSecretKey] = useState('');
  const [setupToken, setSetupToken] = useState('');
  const [force, setForce] = useState(false);
  const [testing, setTesting] = useState(false);
  const [completing, setCompleting] = useState(false);
  const [testMessage, setTestMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [liveStatus, setLiveStatus] = useState<SetupStatus>(status);
  const [polling, setPolling] = useState(modelsStateOf(status) === 'downloading');
  const completingRef = useRef(false);
  const latestStatusRef = useRef<SetupStatus>(status);
  const lastAttemptRef = useRef<{ input: SetupS3Input; token: string } | null>(null);

  const baseInput = (): Omit<SetupS3Input, 'force'> => ({
    s3_endpoint_url: endpoint.trim(),
    s3_bucket: bucket.trim(),
    s3_region: region.trim() || 'us-east-1',
    s3_addressing_style: addressing,
    s3_access_key: accessKey,
    s3_secret_key: secretKey,
  });

  const input = (): SetupS3Input => ({ ...baseInput(), force });

  const testConnection = async () => {
    setTesting(true);
    setError(null);
    setTestMessage(null);
    try {
      const result = await api.testS3Setup(baseInput(), setupToken.trim());
      if (result.ok) {
        setTestMessage('Connection succeeded: the bucket answered a read-only check.');
      } else {
        const code = result.error_code ?? 'unreachable';
        setError(S3_ERROR_TEXT[code] ?? 'The connection test failed.');
      }
    } catch (err) {
      setError(errorText(err, 'The connection test could not run.'));
    } finally {
      setTesting(false);
    }
  };

  // Poll while a completion attempt is in flight (or a download was already
  // running when the page loaded). The polled status is the source of truth
  // for model progress, failure and completion; the long-running
  // completeSetup promise alone is not.
  useEffect(() => {
    if (!polling || done) return;
    let alive = true;
    const tick = async () => {
      try {
        const next = await api.setupStatus();
        if (!alive) return;
        latestStatusRef.current = next;
        setLiveStatus(next);
        if (next.setup_complete) {
          setDone(true);
          setPolling(false);
        } else if (next.models_state === 'failed') {
          setPolling(false);
        } else if (
          (next.models_state === 'not_started' || next.models_state === 'partial') &&
          !completingRef.current
        ) {
          setPolling(false);
        }
      } catch (err) {
        // /setup/* locks out (404) once setup completes.
        if (alive && err instanceof ApiError && err.status === 404) {
          setDone(true);
          setPolling(false);
        }
        // Transient poll failures keep polling.
      }
    };
    void tick();
    const timer = setInterval(() => {
      void tick();
    }, MODELS_POLL_MS);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [polling, done]);

  const submitComplete = async (attemptInput: SetupS3Input, attemptToken: string) => {
    lastAttemptRef.current = { input: attemptInput, token: attemptToken };
    completingRef.current = true;
    setCompleting(true);
    setPolling(true);
    setError(null);
    setTestMessage(null);
    try {
      const result = await api.completeSetup(attemptInput, attemptToken);
      latestStatusRef.current = result;
      setLiveStatus(result);
      if (result.models_state === 'failed') {
        setPolling(false);
      } else if (result.models_state !== 'downloading') {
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
      if (latestStatusRef.current.models_state !== 'failed') {
        setError(errorText(err, 'Setup could not be completed.'));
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

  const modelsState = modelsStateOf(liveStatus);
  const isDownloading = modelsState === 'downloading';
  const formDisabled = completing || isDownloading;
  const modelsFailed = modelsState === 'failed';
  const modelsError = modelsFailed ? modelsErrorText(liveStatus) : null;

  if (done) {
    return (
      <PageLayout
        title="Setup complete"
        subtitle="Object storage is configured"
        icon={<Cog className="text-fg-muted" size={22} />}
      >
        <Alert variant="success" role="status">
          Setup is complete. The API is now available; continue into Dossier.
        </Alert>
        <div className="mt-4">
          <Button
            onClick={() => {
              window.location.assign('/');
            }}
          >
            Continue to Dossier
          </Button>
        </div>
      </PageLayout>
    );
  }

  return (
    <PageLayout
      title="First-run setup"
      subtitle="Configure the S3 object store to finish installing Dossier"
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      <p className="mb-4 text-sm text-fg-muted">
        Dossier stores everything in one external S3 bucket. Enter the endpoint and credentials
        below; the keys are written to the config volume with restrictive file permissions and
        are never sent back by the API. Retrieve the one-time setup token on the host with{' '}
        <code className="text-xs">docker compose exec api cat /config/setup.token</code>, and open
        this page from <code className="text-xs">localhost</code> (or an SSH tunnel) while setup
        is pending.
      </p>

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
      ) : error ? (
        <div className="mb-4">
          <Alert variant="error" role="alert">
            {error}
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

      <Card variant="bordered">
        <CardHeader
          title="S3 object storage"
          description="Test the connection first; completion saves the same values and downloads the model artifacts."
        />
        <CardBody>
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
                  { value: 'path', label: 'Path style' },
                  { value: 'virtual', label: 'Virtual-hosted style' },
                  { value: 'auto', label: 'Auto (client decides)' },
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
                  ? 'A stored access key is already on the config volume. Leave blank to keep it.'
                  : 'Stored on the config volume; never returned by the API.'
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
                  ? 'A stored secret key is already on the config volume. Leave blank to keep it.'
                  : 'Stored on the config volume; never returned by the API.'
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
              hint="One-time token from /config/setup.token on the host (deleted after completion)."
            />
            <CheckboxField
              id="setup-force"
              label="Save anyway without a successful connection test"
              checked={force}
              onChange={setForce}
              hint="Applies when completing setup; Test connection always probes. Use when the bucket is temporarily unreachable; misconfiguration then surfaces in readiness instead. Model artifacts are still downloaded and required to finish setup."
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
        </CardBody>
      </Card>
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
  const [requesting, setRequesting] = useState(false);
  const [polling, setPolling] = useState(false);
  const [directError, setDirectError] = useState<string | null>(null);
  const requestingRef = useRef(false);
  const latestRef = useRef<SetupStatus>(status);

  const modelsState = modelsStateOf(status);
  const downloading = modelsState === 'downloading' || requesting;
  const complete = modelsState === 'complete';
  const partial = modelsState === 'partial';
  const failed = modelsState === 'failed';
  const shouldPoll = polling || modelsState === 'downloading';
  const errorToShow = failed ? modelsErrorText(status) : directError;
  const artifactCount = (status.models_total ?? 0) > 0 ? status.models_total : (status.models_done ?? 0);

  useEffect(() => {
    if (!shouldPoll) return;
    let alive = true;
    const tick = async () => {
      try {
        const next = await api.s3Settings();
        if (!alive) return;
        latestRef.current = next;
        onStatus(next);
        if (
          next.models_state === 'complete' ||
          next.models_state === 'failed' ||
          next.models_state === 'partial'
        ) {
          setPolling(false);
        } else if (next.models_state === 'not_started' && !requestingRef.current) {
          setPolling(false);
        }
      } catch {
        // Transient poll failures keep polling.
      }
    };
    void tick();
    const timer = setInterval(() => {
      void tick();
    }, MODELS_POLL_MS);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [shouldPoll, onStatus]);

  const startDownload = async () => {
    requestingRef.current = true;
    setRequesting(true);
    setPolling(true);
    setDirectError(null);
    try {
      const result = await api.downloadModels();
      latestRef.current = result;
      onStatus(result);
      if (
        result.models_state === 'complete' ||
        result.models_state === 'failed' ||
        result.models_state === 'partial'
      ) {
        setPolling(false);
      }
      // Otherwise keep polling s3Settings() until a terminal state.
    } catch (err) {
      // Prefer the polled state: if it already reports failure, its friendly
      // error is shown instead of this rejection.
      if (latestRef.current.models_state !== 'failed') {
        setDirectError(errorText(err, 'The model download could not be started.'));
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
      {modelsState === 'not_started' && !downloading && !directError ? (
        <p className="text-sm text-fg-muted">
          Model artifacts have not been downloaded to the bucket yet.
        </p>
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
            {failed ? 'Retry download models' : 'Download models'}
          </Button>
        </div>
      ) : null}
    </div>
  );
}

function s3Rows(status: SetupStatus | null): SettingRow[] {
  const present = (value: boolean) =>
    value ? 'stored on the config volume' : 'not stored';
  return [
    {
      label: 'Endpoint',
      value: status?.s3_endpoint_url ?? 'not configured',
      hint: 'External S3-compatible endpoint',
    },
    { label: 'Bucket', value: status?.s3_bucket ?? 'not configured' },
    { label: 'Region', value: status?.s3_region ?? 'not configured' },
    { label: 'Addressing style', value: status?.s3_addressing_style ?? 'not configured' },
    { label: 'Access key', value: present(status?.access_key_present ?? false) },
    { label: 'Secret key', value: present(status?.secret_key_present ?? false) },
  ];
}

const OPERATOR_HINT = 'Set via DOSSIER_* environment variables; restart workers to apply.';

function onOff(value: boolean): string {
  return value ? 'on' : 'off';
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
        <p className="mb-2 text-xs text-fg-subtle">{OPERATOR_HINT}</p>
        <SettingTable rows={rows} />
      </CardBody>
    </Card>
  );
}

function languageRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: 'ASR backend', value: facts.asr_backend },
    {
      label: 'ASR language',
      value: facts.asr_language ?? 'auto',
      hint: facts.asr_language ? undefined : 'Detected per episode when auto',
    },
  ];
}

function thresholdRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: 'Voice floor', value: String(facts.voice_floor) },
    { label: 'Voice margin', value: String(facts.voice_margin) },
    { label: 'Face floor', value: String(facts.face_floor) },
    { label: 'Face margin', value: String(facts.face_margin) },
    { label: 'Voice AS-norm', value: onOff(facts.voice_asnorm) },
    { label: 'Voice QMF k', value: String(facts.voice_qmf_k) },
  ];
}

function backendRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: 'Face detector', value: facts.face_backend },
    { label: 'Diarizer', value: facts.diarizer_backend },
    { label: 'Active speaker (ASD)', value: facts.asd_backend },
    { label: 'Voice embeddings', value: facts.voice_backend },
    { label: 'Face embeddings', value: facts.face_embed_backend ?? 'not configured' },
    { label: 'Voice activity (VAD)', value: facts.vad_backend },
    { label: 'ASD included', value: onOff(facts.include_asd) },
    { label: 'ASD aggregation', value: facts.asd_aggregation },
    { label: 'ASD smoothing frames', value: String(facts.asd_smoothing_frames) },
    { label: 'ASD competition', value: onOff(facts.asd_competition) },
    { label: 'ASD tracked crops', value: onOff(facts.asd_tracked_crops) },
    { label: 'Voice window', value: `${facts.voice_window_s}s` },
    { label: 'Voice minimum window', value: `${facts.voice_min_window_s}s` },
    { label: 'Voice maximum windows', value: String(facts.voice_max_windows) },
  ];
}

function pathLimitRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: 'Models directory', value: facts.models_dir },
    {
      label: 'Upload size cap',
      value: formatBytes(facts.upload_max_bytes),
      hint: `${facts.upload_max_bytes} bytes per upload`,
    },
    { label: 'Upload file cap', value: String(facts.upload_max_files) },
    { label: 'Queues', value: facts.queue_names },
  ];
}

export function SettingsPage() {
  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [operator, setOperator] = useState<OperatorSettings | null>(null);
  const [operatorError, setOperatorError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const setup = await api.setupStatus();
        if (!setup.setup_complete) {
          if (alive) setStatus(setup);
          return;
        }
        // /setup/* locks out after completion; fall through to the
        // post-setup facts surface below.
      } catch (err) {
        // 404 from /setup/status means setup already completed.
        if (!(err instanceof ApiError && err.status === 404)) {
          if (alive) setLoadError(errorText(err, 'Could not load setup status.'));
          return;
        }
      }
      try {
        const facts = await api.s3Settings();
        if (alive) setStatus(facts);
      } catch (err) {
        if (alive) setLoadError(errorText(err, 'Could not load storage settings.'));
      }
    };
    void load().finally(() => {
      if (alive) setLoading(false);
    });
    return () => {
      alive = false;
    };
  }, []);

  // Operator facts load independently of the S3 facts above: a failure here
  // surfaces as its own inline error and never blanks the S3 card. Gate on a
  // loaded, setup-complete status: when the initial load failed (status is
  // null) the operator fetch must not fire a second, stacked alert.
  const showOperator = !loading && status?.setup_complete === true;
  useEffect(() => {
    if (!showOperator) return;
    let alive = true;
    const load = async () => {
      try {
        const facts = await api.operatorSettings();
        if (alive) setOperator(facts);
      } catch (err) {
        if (alive) setOperatorError(errorText(err, 'Could not load operator settings.'));
      }
    };
    void load();
    return () => {
      alive = false;
    };
  }, [showOperator]);

  if (loading) {
    return (
      <PageLayout
        title="Settings"
        subtitle="Object storage (S3)"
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
      subtitle="Language, thresholds, paths and backend selection"
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      <p className="mb-4 text-sm text-fg-muted">
        Operator S3 settings persist server-side on the config volume. Credential values are
        never shown here; only whether they are stored.
      </p>

      {loadError ? (
        <div className="mb-4">
          <Alert variant="error" role="alert">
            {loadError}
          </Alert>
        </div>
      ) : null}

      <div className="mb-4">
        <Alert variant="warn" role="status">
          Storage credentials are rotated host-side only: replace the files under{' '}
          <code className="text-xs">/config/secrets/</code> on the config volume (or re-run setup
          on a fresh volume), then restart workers. Workers pick up new S3 settings for newly
          constructed jobs without an API restart, but startup model materialization runs only
          at worker startup, so restart workers after rotating credentials or completing a
          first-run setup while they were already running.
        </Alert>
      </div>

      <div>
        <Card variant="bordered">
          <CardHeader
            title="Object storage (S3)"
            description="Configured by the first-run wizard; values are read live, secrets never leave the host."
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
          <OperatorCard
            title="Language & speech"
            description="Speech recognition settings for transcription."
            rows={languageRows(operator)}
          />
          <OperatorCard
            title="Matching thresholds"
            description="Calibrated model thresholds, when present, override these settings and are shown in Identity review."
            rows={thresholdRows(operator)}
          />
          <OperatorCard
            title="Backends"
            description="Detector, diarization, voice, face and active-speaker processing."
            rows={backendRows(operator)}
          />
          <OperatorCard
            title="Paths & limits"
            description="Model storage, upload caps and worker queues."
            rows={pathLimitRows(operator)}
          />
        </div>
      ) : null}
    </PageLayout>
  );
}
