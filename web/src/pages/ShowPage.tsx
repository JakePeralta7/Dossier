import { ArrowLeft, Clapperboard } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import {
  Breadcrumbs,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  PageLayout,
} from '@ui';

export function ShowPage() {
  const { id = '' } = useParams<{ id: string }>();

  return (
    <PageLayout
      title="Show"
      subtitle={id || 'Unknown show'}
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: id || 'Show' },
          ]}
        />
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Episodes" description="Masters ingested into this show." />
          <CardBody>
            <EmptyState title="No episodes" description="Episode ingest arrives in M2." />
          </CardBody>
        </Card>
        <Card variant="bordered" padding="none">
          <CardHeader
            title="Roster"
            description="People, voiceprints, seats and consent."
            actions={
              <Link className="text-sm text-accent-600 hover:underline" to={`/shows/${id}/people`}>
                Open roster
              </Link>
            }
          />
          <CardBody>
            <EmptyState title="No people" description="The roster editor arrives in M2/M4." />
          </CardBody>
        </Card>
      </div>
      <Link
        className="mt-6 inline-flex items-center gap-1.5 text-sm text-fg-muted hover:text-fg"
        to="/shows"
      >
        <ArrowLeft size={15} /> Back to shows
      </Link>
    </PageLayout>
  );
}
