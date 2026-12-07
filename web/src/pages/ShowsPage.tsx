import { Clapperboard, Plus } from 'lucide-react';
import { Button, EmptyState, PageLayout } from '@ui';

export function ShowsPage() {
  return (
    <PageLayout
      title="Shows"
      subtitle="One roster per show: people, seats, mics and episodes."
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      actions={
        <Button disabled title="Show creation arrives in M2">
          <Plus size={16} /> New show
        </Button>
      }
    >
      <EmptyState
        title="No shows yet"
        description="Create a show to hold its episodes and roster. The create endpoint arrives with M2, after the data foundation in M1."
        icon={<Clapperboard size={28} />}
      />
    </PageLayout>
  );
}
