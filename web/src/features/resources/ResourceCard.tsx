import { Archive, ExternalLink, Pencil, RefreshCw, RotateCcw } from 'lucide-react';
import {
  Badge,
  Button,
  Card,
  CardBody,
  CardFooter,
  CardHeader,
  buttonVariants,
} from '@ui';
import { api } from '../../api/client';
import type { Resource } from '../../api/types';
import { formatBytes, kindLabel, resourceFacts } from './kinds';
import { ResourcePreview } from './ResourcePreview';

export interface ResourceCardProps {
  resource: Resource;
  onReplace: (resource: Resource) => void;
  onEdit: (resource: Resource) => void;
  onArchive: (resource: Resource) => void;
  onRestore: (resource: Resource) => void;
  restoring?: boolean;
}

/** One catalog entry: identity, kind facts, a live preview and lifecycle actions. */
export function ResourceCard({
  resource,
  onReplace,
  onEdit,
  onArchive,
  onRestore,
  restoring = false,
}: ResourceCardProps) {
  const archived = resource.archived_at !== null;
  const facts = resourceFacts(resource);
  const fileUrl = api.resourceFileUrl(resource.show_id, resource.id);

  return (
    <Card variant="bordered" padding="none" className="flex flex-col">
      <CardHeader
        title={resource.name}
        description={`${resource.filename} · ${resource.mime} · ${formatBytes(resource.size_bytes)}`}
        actions={
          <>
            <Badge variant="info">{kindLabel(resource.kind)}</Badge>
            {archived ? <Badge variant="neutral">Archived</Badge> : null}
          </>
        }
      />
      <CardBody className="flex-1 space-y-3">
        {facts.length > 0 ? (
          <p className="text-xs text-fg-muted">{facts.join(' · ')}</p>
        ) : null}
        <ResourcePreview resource={resource} />
      </CardBody>
      <CardFooter className="flex flex-wrap gap-2">
        <a
          href={fileUrl}
          target="_blank"
          rel="noreferrer"
          className={buttonVariants({ variant: 'ghost', size: 'sm' })}
        >
          <ExternalLink size={14} /> Open file
        </a>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => onReplace(resource)}
          aria-label={`Replace file for ${resource.name}`}
        >
          <RefreshCw size={14} /> Replace
        </Button>
        <Button
          size="sm"
          variant="ghost"
          onClick={() => onEdit(resource)}
          aria-label={`Edit ${resource.name}`}
        >
          <Pencil size={14} /> Edit
        </Button>
        {archived ? (
          <Button
            size="sm"
            variant="secondary"
            loading={restoring}
            onClick={() => onRestore(resource)}
            aria-label={`Restore ${resource.name}`}
          >
            <RotateCcw size={14} /> Restore
          </Button>
        ) : (
          <Button
            size="sm"
            variant="danger-outline"
            onClick={() => onArchive(resource)}
            aria-label={`Archive ${resource.name}`}
          >
            <Archive size={14} /> Archive
          </Button>
        )}
      </CardFooter>
    </Card>
  );
}
