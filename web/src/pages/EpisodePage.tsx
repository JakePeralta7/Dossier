import { Film, Scissors, Users } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import {
  Breadcrumbs,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  PageLayout,
} from '@ui';

export function EpisodePage() {
  const { id = '' } = useParams<{ id: string }>();

  return (
    <PageLayout
      title="Episode"
      subtitle={id || 'Unknown episode'}
      maxWidth="xl"
      icon={<Film className="text-fg-muted" size={22} />}
      breadcrumbs={<Breadcrumbs items={[{ label: 'Shows', to: '/shows' }, { label: id || 'Episode' }]} />}
      actions={
        <Link className="text-sm text-accent-600 hover:underline" to={`/episodes/${id}/mapping`}>
          <Scissors className="mr-1 inline" size={15} /> Mapping
        </Link>
      }
    >
      <Card variant="bordered" padding="none">
        <CardHeader title="Timeline" description="Video, waveform, speaker lanes and face tracks." />
        <CardBody>
          <EmptyState
            title="Timeline not available yet"
            description="Playback and the timeline feature are built in M2 and M3. The route is already in place so links stay stable."
            icon={<Film size={28} />}
          />
        </CardBody>
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card variant="bordered" padding="none">
          <CardHeader title="Speaker turns" description="Diarized clusters, before human mapping." />
          <CardBody>
            <EmptyState title="No turns" description="Diarization arrives in M3." icon={<Users size={24} />} />
          </CardBody>
        </Card>
        <Card variant="bordered" padding="none">
          <CardHeader title="Face tracks" description="Detections per camera angle." />
          <CardBody>
            <EmptyState title="No tracks" description="Face detection arrives in M3." icon={<Users size={24} />} />
          </CardBody>
        </Card>
      </div>
    </PageLayout>
  );
}
