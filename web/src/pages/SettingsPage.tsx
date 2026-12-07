import { Cog } from 'lucide-react';
import { Card, CardBody, CardHeader, PageLayout } from '@ui';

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

export function SettingsPage() {
  return (
    <PageLayout
      title="Settings"
      subtitle="Language, thresholds, paths and backend selection"
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      <p className="mb-4 text-sm text-fg-muted">
        Settings are environment-driven and read-only in v1. Every value below comes from a{' '}
        <code className="text-xs">DOSSIER_*</code> environment variable; change it in{' '}
        <code className="text-xs">.env</code> and restart the stack. Calibrated thresholds written
        by a voice run are stored with the model and used by the Pensieve export.
      </p>

      <div className="grid gap-4 lg:grid-cols-2">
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
