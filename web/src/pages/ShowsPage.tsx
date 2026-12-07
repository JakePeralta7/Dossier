import { useEffect, useState } from 'react';
import { Clapperboard, Plus } from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
} from '@ui';
import { api } from '../api/client';
import type { Show } from '../api/types';

export function ShowsPage() {
  const [shows, setShows] = useState<Show[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await api.listShows();
      setShows(page.items);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) {
      setFormError('Give the show a name.');
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const show = await api.createShow(trimmed);
      setShows((current) => [show, ...current]);
      setName('');
      setOpen(false);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Could not create the show.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <PageLayout
      title="Shows"
      subtitle="One roster per show: people, seats, mics and episodes."
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      actions={
        <Button onClick={() => setOpen(true)}>
          <Plus size={16} /> New show
        </Button>
      }
    >
      {loading ? (
        <Loading label="Loading shows…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : shows.length === 0 ? (
        <EmptyState
          title="No shows yet"
          description="Create a show to hold its episodes and roster."
          icon={<Clapperboard size={28} />}
          action={
            <Button onClick={() => setOpen(true)}>
              <Plus size={16} /> Create the first show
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
                    <p className="mt-1 text-sm text-fg-muted">
                      Language {show.language.toUpperCase()}
                    </p>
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
        description="A show groups episodes, people and the mics in the room."
        footer={
          <>
            <Button variant="secondary" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button onClick={() => void create()} loading={saving}>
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
          <Input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="Morning Show"
            autoFocus
          />
        </Field>
      </Dialog>
    </PageLayout>
  );
}
