import {
  Activity,
  Clapperboard,
  ListChecks,
  Users,
} from 'lucide-react';
import {
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  PageLayout,
  StatCard,
} from '@ui';

export function DashboardPage() {
  return (
    <PageLayout
      title="Dashboard"
      subtitle="Shows, running jobs and recent episodes"
      icon={<Activity className="text-fg-muted" size={22} />}
    >
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Shows" value="0" icon={<Clapperboard size={18} />} to="/shows" />
        <StatCard label="Episodes" value="0" icon={<Activity size={18} />} to="/shows" />
        <StatCard label="Running jobs" value="0" icon={<ListChecks size={18} />} to="/jobs" />
        <StatCard label="People" value="0" icon={<Users size={18} />} to="/shows" />
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Recent episodes" description="Ingest a master to begin the roster." />
          <CardBody>
            <EmptyState
              title="No episodes yet"
              description="Episode ingest arrives with milestone M2. This shell is wired to the same API and UI mount the finished app uses."
            />
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader title="Running jobs" description="CPU and GPU queues." />
          <CardBody>
            <EmptyState
              title="No jobs running"
              description="Probe, detection, diarization and export jobs will appear here once the queue is wired in M3."
            />
          </CardBody>
        </Card>
      </div>

      <Card className="mt-6" variant="bordered">
        <CardHeader
          title="Scaffold status"
          description="M0 installs the infrastructure; functionality lands milestone by milestone."
        />
        <CardBody>
          <ul className="grid gap-2 text-sm text-fg-muted sm:grid-cols-2">
            <li>API, migrations and Compose topology: ready</li>
            <li>SPA shell and security headers: ready</li>
            <li>Database models and repositories: M1</li>
            <li>Ingest and playback: M2</li>
          </ul>
        </CardBody>
      </Card>
    </PageLayout>
  );
}
