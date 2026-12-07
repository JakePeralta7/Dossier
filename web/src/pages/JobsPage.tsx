import { ListChecks } from 'lucide-react';
import { Card, CardBody, CardHeader, EmptyState, PageLayout } from '@ui';

export function JobsPage() {
  return (
    <PageLayout
      title="Jobs"
      subtitle="Queue, progress and logs"
      icon={<ListChecks className="text-fg-muted" size={22} />}
    >
      <Card variant="bordered" padding="none">
        <CardHeader
          title="Queue"
          description="CPU jobs run on worker; GPU jobs acquire a per-device lock before starting."
        />
        <CardBody>
          <EmptyState
            title="No jobs"
            description="arq, the task registry and job progress arrive in M3. The /api/jobs routes land with M2/M3."
            icon={<ListChecks size={28} />}
          />
        </CardBody>
      </Card>
    </PageLayout>
  );
}
