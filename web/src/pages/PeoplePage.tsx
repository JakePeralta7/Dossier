import { UserPlus, Users } from 'lucide-react';
import { useParams } from 'react-router-dom';
import {
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  PageLayout,
} from '@ui';

export function PeoplePage() {
  const { id = '' } = useParams<{ id: string }>();

  return (
    <PageLayout
      title="People"
      subtitle={`Roster, voiceprints, seats and consent · ${id || 'unknown show'}`}
      icon={<Users className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: id || 'Show', to: `/shows/${id}` },
            { label: 'People' },
          ]}
        />
      }
      actions={
        <Button disabled title="Person creation arrives in M2">
          <UserPlus size={16} /> Add person
        </Button>
      }
    >
      <Card variant="bordered" padding="none">
        <CardHeader
          title="Roster"
          description="Consent is recorded per person; exports refuse a person without it."
        />
        <CardBody>
          <EmptyState
            title="No people yet"
            description="People, voiceprints, seats and mics are introduced with the M1 data foundation and M2 API."
            icon={<Users size={28} />}
          />
        </CardBody>
      </Card>
    </PageLayout>
  );
}
