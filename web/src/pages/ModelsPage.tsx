import { Boxes } from 'lucide-react';
import { Card, CardBody, CardHeader, EmptyState, PageLayout } from '@ui';

export function ModelsPage() {
  return (
    <PageLayout
      title="Models"
      subtitle="Training runs, metrics and export"
      icon={<Boxes className="text-fg-muted" size={22} />}
    >
      <Card variant="bordered" padding="none">
        <CardHeader
          title="Training runs"
          description="Fine-tune only when the eval says the model, not the thresholds, is the bottleneck."
        />
        <CardBody>
          <EmptyState
            title="No model runs"
            description="The eval harness and training runs arrive in M5–M7. This page already owns the stable route."
            icon={<Boxes size={28} />}
          />
        </CardBody>
      </Card>
    </PageLayout>
  );
}
