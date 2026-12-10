import { useEffect, useState, type FormEvent } from 'react';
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
  PageLayout,
  SelectField,
} from '@ui';
import { api, type SetupS3Input } from '../api/client';
import { ApiError } from '../api/errors';
import type { S3AddressingStyle, SetupStatus } from '../api/types';

interface SettingRow {
  label: string;
  value: string;
  hint?: string;
}

const backends: SettingRow[] = [
  { label: 'Face detector', value: 'yunet', hint: 'OpenCV YuNet, CPU' },
  { label: 'Diarizer', value: 'sherpa', hint: 'sherpa-onnx segmentation' },
  { label: 'Active speaker', value: 'light-asd', hint: 'Light-ASD, GPU' },
  { label: 'Voice embedder', value: 'eres2net', hint: 'ERes2Net, 192-d' },
  { label: 'Face embedder', value: 'disabled', hint: 'ArcFace is optional and licensed non-commercially' },
];

const thresholds: SettingRow[] = [
  { label: 'match_floor', value: '0.65', hint: 'Minimum cosine score to accept a name' },
  { label: 'match_margin', value: '0.06', hint: 'Lead over the runner-up' },
  { label: 'asd_floor', value: '0.5', hint: 'Active-speaker score floor' },
  { label: 'asd_ratio', value: '1.4', hint: 'Incumbent must be beaten by this ratio' },
  { label: 'asd_hold_s', value: '0.4', hint: 'Hysteresis hold time' },
  { label: 'asd_min_run_s', value: '0.3', hint: 'Minimum run before switching' },
];

const paths: SettingRow[] = [
  { label: 'datasets', value: '/data/datasets' },
  { label: 'models', value: '/data/models' },
  { label: 'runs', value: '/data/runs' },
  { label: 'exports', value: '/data/exports' },
];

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

  const input = (): SetupS3Input => ({
    s3_endpoint_url: endpoint.trim(),
    s3_bucket: bucket.trim(),
    s3_region: region.trim() || 'us-east-1',
    s3_addressing_style: addressing,
    s3_access_key: accessKey,
    s3_secret_key: secretKey,
    force,
  });

  const testConnection = async () => {
    setTesting(true);
    setError(null);
    setTestMessage(null);
    try {
      const result = await api.testS3Setup(input(), setupToken.trim());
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

  const complete = async (event: FormEvent) => {
    event.preventDefault();
    setCompleting(true);
    setError(null);
    setTestMessage(null);
    try {
      await api.completeSetup(input(), setupToken.trim());
      setDone(true);
    } catch (err) {
      setError(errorText(err, 'Setup could not be completed.'));
    } finally {
      setCompleting(false);
    }
  };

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

      {error ? (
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
          description="Test the connection first; completion saves the same values."
        />
        <CardBody>
          <form onSubmit={(event) => void complete(event)} className="space-y-4">
            <FormField
              id="setup-endpoint"
              label="Endpoint URL"
              value={endpoint}
              onChange={setEndpoint}
              placeholder="s3.example.test:9000 or https://s3.example.test:9000"
              required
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
              autoComplete="off"
            />
            <div className="grid gap-4 sm:grid-cols-2">
              <FormField
                id="setup-region"
                label="Region"
                value={region}
                onChange={setRegion}
                placeholder="us-east-1"
                autoComplete="off"
              />
              <SelectField
                id="setup-addressing"
                label="Addressing style"
                value={addressing}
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
              autoComplete="off"
              hint="One-time token from /config/setup.token on the host (deleted after completion)."
            />
            <CheckboxField
              id="setup-force"
              label="Save anyway without a successful connection test"
              checked={force}
              onChange={setForce}
              hint="Use when the bucket is temporarily unreachable; misconfiguration then surfaces in readiness instead."
            />
            <div className="flex flex-wrap items-center justify-end gap-3 pt-2">
              <Button
                type="button"
                variant="secondary"
                onClick={() => void testConnection()}
                loading={testing}
                disabled={completing}
              >
                Test connection
              </Button>
              <Button type="submit" loading={completing} disabled={testing}>
                Complete setup
              </Button>
            </div>
          </form>
        </CardBody>
      </Card>
    </PageLayout>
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

export function SettingsPage() {
  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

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

  if (loading) {
    return (
      <PageLayout
        title="Settings"
        subtitle="Language, thresholds, paths and backend selection"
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
        never shown here; only whether they are stored. Calibrated thresholds written by a voice
        run are stored with the model and used by the Pensieve export.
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

      <div className="grid gap-4 lg:grid-cols-2">
        <Card variant="bordered">
          <CardHeader
            title="Object storage (S3)"
            description="Configured by the first-run wizard; values are read live, secrets never leave the host."
          />
          <CardBody>
            <SettingTable rows={s3Rows(status)} />
          </CardBody>
        </Card>

        <Card variant="bordered">
          <CardHeader title="Backends" description="Resolved by name from the backend registries." />
          <CardBody>
            <SettingTable rows={backends} />
          </CardBody>
        </Card>

        <Card variant="bordered">
          <CardHeader title="Thresholds" description="A wrong name is worse than a missed one." />
          <CardBody>
            <SettingTable rows={thresholds} />
          </CardBody>
        </Card>

        <Card variant="bordered">
          <CardHeader title="Data paths" description="Named volumes in Compose; never repository paths." />
          <CardBody>
            <SettingTable rows={paths} />
          </CardBody>
        </Card>

        <Card variant="bordered">
          <CardHeader title="Runtime" description="One install, one team, LAN or VPN." />
          <CardBody>
            <SettingTable
              rows={[
                { label: 'API', value: 'http://127.0.0.1:8000', hint: 'Only the API publishes a port' },
                { label: 'UI', value: '/ui/', hint: 'Vite base path, served by FastAPI' },
                { label: 'Database', value: 'postgres 19 + pgvector 0.8.7' },
                { label: 'Queue', value: 'valkey 8 + arq' },
              ]}
            />
          </CardBody>
        </Card>
      </div>
    </PageLayout>
  );
}
