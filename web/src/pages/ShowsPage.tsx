import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Breadcrumbs,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
} from "@ui";
import { Clapperboard, Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { errorText } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { Page, Show } from "../api/types";

export function ShowsPage() {
  const queryClient = useQueryClient();
  const showsQuery = useQuery({
    queryKey: QUERY_KEYS.shows.list(100, 0),
    queryFn: ({ signal }) => api.listShows(100, 0, signal),
  });
  const shows = showsQuery.data?.items ?? [];
  const loading = showsQuery.isPending;
  const error = showsQuery.error;
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const createShow = useMutation({ mutationFn: (trimmed: string) => api.createShow(trimmed) });

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) {
      setFormError("Give the show a name.");
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const show = await createShow.mutateAsync(trimmed);
      queryClient.setQueryData<Page<Show>>(QUERY_KEYS.shows.list(100, 0), (current) =>
        current
          ? { ...current, items: [show, ...current.items], total: current.total + 1 }
          : current,
      );
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.shows.all() });
      setName("");
      setOpen(false);
    } catch (err) {
      setFormError(errorText(err, "Could not create the show."));
    } finally {
      setSaving(false);
    }
  };

  return (
    <PageLayout
      title="Shows"
      breadcrumbs={<Breadcrumbs items={[{ label: "Shows" }]} />}
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      actions={
        <Button className="touch-target" onClick={() => setOpen(true)}>
          <Plus size={16} /> New show
        </Button>
      }
    >
      {loading ? (
        <Loading label="Loading shows…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void showsQuery.refetch()} />
      ) : shows.length === 0 ? (
        <EmptyState
          title="No shows yet"
          icon={<Clapperboard size={28} />}
          action={
            <Button className="touch-target" onClick={() => setOpen(true)}>
              <Plus size={16} /> New show
            </Button>
          }
        />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {shows.map((show) => (
            <Link key={show.id} to={`/shows/${show.id}`} className="group">
              <Card
                variant="bordered"
                className="h-full transition-colors group-hover:border-accent-500"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <h2 className="truncate text-section-title text-fg">{show.name}</h2>
                  </div>
                  <Clapperboard className="shrink-0 text-fg-subtle" size={20} />
                </div>
                <p className="mt-3 text-xs text-fg-faint">
                  Created {new Date(show.created_at).toLocaleDateString()}
                </p>
              </Card>
            </Link>
          ))}
        </div>
      )}

      <Dialog
        open={open}
        onOpenChange={setOpen}
        title="New show"
        footer={
          <>
            <Button variant="secondary" className="touch-target" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button className="touch-target" onClick={() => void create()} loading={saving}>
              Create show
            </Button>
          </>
        }
      >
        <Field
          label="Name"
          hint="Shown throughout the app; must be unique."
          error={formError ?? undefined}
        >
          <Input value={name} onChange={(event) => setName(event.target.value)} autoFocus />
        </Field>
      </Dialog>
    </PageLayout>
  );
}
