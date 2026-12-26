import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Card,
  CardBody,
  CardHeader,
  EmptyState,
  ErrorState,
  FileDropZone,
  Loading,
  Switch,
  Tabs,
} from "@ui";
import { Plus } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Resource, ResourceKind } from "../../api/types";
import { ALL_RESOURCE_ACCEPT, inferKind, kindLabel, RESOURCE_KINDS } from "./kinds";
import { ResourceCard } from "./ResourceCard";
import {
  ResourceArchiveDialog,
  ResourceEditDialog,
  ResourceUploadDialog,
  type ResourceUploadState,
} from "./ResourceDialog";

const CATALOG_LIMIT = 500;

/**
 * The show's resource catalog: kind filters with counts, archived filtering,
 * uploads, previews and lifecycle actions. Nothing here is seeded; an empty
 * catalog is the normal first-run state and the empty state is the onboarding
 * path.
 */
export function ResourcesPanel({ showId }: { showId: string }) {
  const queryClient = useQueryClient();
  const [kind, setKind] = useState<ResourceKind>("font");
  const [includeArchived, setIncludeArchived] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [actionError, setActionError] = useState<string | null>(null);
  const [upload, setUpload] = useState<ResourceUploadState | null>(null);
  const [editTarget, setEditTarget] = useState<Resource | null>(null);
  const [archiveTarget, setArchiveTarget] = useState<Resource | null>(null);
  const [restoringId, setRestoringId] = useState<string | null>(null);
  const resourcesQuery = useQuery({
    queryKey: QUERY_KEYS.shows.resources(showId, {
      includeArchived,
      limit: CATALOG_LIMIT,
    }),
    queryFn: ({ signal }) =>
      api.listResources(showId, { includeArchived, limit: CATALOG_LIMIT }, signal),
    enabled: Boolean(showId),
  });
  // When archived resources are hidden, a one-item unfiltered request
  // supplies the catalog total the empty state is judged on.
  const catalogQuery = useQuery({
    queryKey: QUERY_KEYS.shows.resources(showId, { includeArchived: true, limit: 1 }),
    queryFn: ({ signal }) => api.listResources(showId, { includeArchived: true, limit: 1 }, signal),
    enabled: Boolean(showId) && !includeArchived,
  });
  const resources = resourcesQuery.data?.items ?? [];
  const catalogTotal: number | null = includeArchived
    ? (resourcesQuery.data?.total ?? null)
    : (catalogQuery.data?.total ?? null);
  const loading = resourcesQuery.isPending;
  const error = resourcesQuery.error ?? catalogQuery.error;
  const restoreMut = useMutation({
    mutationFn: (resourceId: string) => api.restoreResource(showId, resourceId),
  });
  const load = async () => {
    await queryClient.invalidateQueries({ queryKey: ["shows", showId, "resources"] });
  };

  const counts = useMemo(() => {
    const next: Record<string, number> = {};
    for (const resource of resources) {
      next[resource.kind] = (next[resource.kind] ?? 0) + 1;
    }
    return next;
  }, [resources]);

  const visible = resources.filter((resource) => resource.kind === kind);
  const kindTabs = RESOURCE_KINDS.map((option) => ({
    id: option.id,
    label: `${option.label} (${counts[option.id] ?? 0})`,
  }));

  const afterMutation = async (message: string) => {
    setActionError(null);
    await load();
    setAnnouncement(message);
  };

  const restore = async (resource: Resource) => {
    setActionError(null);
    setRestoringId(resource.id);
    try {
      const saved = await restoreMut.mutateAsync(resource.id);
      await load();
      setAnnouncement(`Resource “${saved.name}” restored.`);
    } catch (err) {
      setActionError(errorText(err, "Could not restore the resource."));
    } finally {
      setRestoringId(null);
    }
  };

  const addResourceButton = (
    <Button onClick={() => setUpload({ mode: "create", kind, file: null })}>
      <Plus size={16} /> Add resource
    </Button>
  );

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Resources"
        description="Nothing is bundled: upload what you use."
        actions={addResourceButton}
      />
      <CardBody className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Tabs
            tabs={kindTabs}
            activeTab={kind}
            onChange={(id) => setKind(id as ResourceKind)}
            variant="segmented"
            label="Resource kind"
          />
          <div className="flex items-center gap-2">
            <span id="include-archived-label" className="text-sm text-fg-muted">
              Include archived
            </span>
            <Switch
              checked={includeArchived}
              onCheckedChange={setIncludeArchived}
              aria-labelledby="include-archived-label"
            />
          </div>
        </div>

        <p role="status" aria-live="polite" className="sr-only">
          {announcement}
        </p>
        {actionError ? (
          <Alert variant="error" role="alert">
            {actionError}
          </Alert>
        ) : null}

        <FileDropZone
          accept={ALL_RESOURCE_ACCEPT}
          onFiles={(files) => {
            const file = files[0];
            if (!file) return;
            setUpload({
              mode: "create",
              kind: inferKind(file.name, kind),
              file,
            });
          }}
          title="Drop a file to add a resource"
          hint="Nothing uploads until you confirm."
        />

        {loading && resources.length === 0 ? (
          <Loading label="Loading resources…" />
        ) : error ? (
          <ErrorState error={error} onRetry={() => void load()} />
        ) : visible.length === 0 ? (
          <EmptyState
            title={catalogTotal === 0 ? "No resources yet" : `No ${kindLabel(kind)} resources`}
            description={
              catalogTotal === 0
                ? "Upload your own and they become available to the editor and its pickers."
                : "Upload a resource to add one here."
            }
            action={addResourceButton}
          />
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {visible.map((resource) => (
              <ResourceCard
                key={resource.id}
                resource={resource}
                onReplace={(target) => setUpload({ mode: "replace", resource: target, file: null })}
                onEdit={setEditTarget}
                onArchive={setArchiveTarget}
                onRestore={(target) => void restore(target)}
                restoring={restoringId === resource.id}
              />
            ))}
          </div>
        )}
      </CardBody>

      <ResourceUploadDialog
        showId={showId}
        state={upload}
        onOpenChange={(open) => {
          if (!open) setUpload(null);
        }}
        onSaved={(_resource, message) => {
          setUpload(null);
          void afterMutation(message);
        }}
      />
      <ResourceEditDialog
        showId={showId}
        resource={editTarget}
        onOpenChange={(open) => {
          if (!open) setEditTarget(null);
        }}
        onSaved={(_resource, message) => {
          setEditTarget(null);
          void afterMutation(message);
        }}
      />
      <ResourceArchiveDialog
        showId={showId}
        resource={archiveTarget}
        onOpenChange={(open) => {
          if (!open) setArchiveTarget(null);
        }}
        onArchived={(resource) => {
          setArchiveTarget(null);
          void afterMutation(`Resource “${resource.name}” archived.`);
        }}
      />
    </Card>
  );
}
