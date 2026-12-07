import { Scissors } from 'lucide-react';
import { useParams } from 'react-router-dom';
import { Breadcrumbs, Card, CardBody, EmptyState, PageLayout } from '@ui';

export function MappingPage() {
  const { id = '' } = useParams<{ id: string }>();

  return (
    <PageLayout
      title="Mapping"
      subtitle={`Cluster ↔ person ↔ face track · ${id || 'unknown episode'}`}
      icon={<Scissors className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: id || 'Episode', to: `/episodes/${id}` },
            { label: 'Mapping' },
          ]}
        />
      }
    >
      <Card variant="bordered" padding="none">
        <CardBody>
          <EmptyState
            title="Nothing to map yet"
            description="Mapping arrives in M4, after diarization and face detection produce clusters. Confirmed mappings are the only rows exported."
            icon={<Scissors size={28} />}
          />
        </CardBody>
      </Card>
    </PageLayout>
  );
}
