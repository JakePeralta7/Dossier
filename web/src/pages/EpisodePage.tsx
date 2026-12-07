import { useEffect, useState } from 'react';
import { Film, Scissors, Users } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import {
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  Dialog,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Loading,
  PageLayout,
  StatusBadge,
  cn,
  type BadgeVariant,
} from '@ui';
import { api } from '../api/client';
import type { EpisodeDetail, Source } from '../api/types';
import { formatDuration, isVideoSource, sourceDetail } from '../api/format';

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: 'neutral',
  ingesting: 'warning',
  ready: 'success',
  failed: 'danger',
};

export function EpisodePage() {
  const { id = '' } = useParams<{ id: string }>();
  const [episode, setEpisode] = useState<EpisodeDetail | null>(null);
  const [selectedId, setSelectedId] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  const [open, setOpen] = useState(false);
  const [serverPath, setServerPath] = useState('');
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const load = async () => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const detail = await api.getEpisode(id);
      setEpisode(detail);
      setSelectedId((current) => {
        if (detail.sources.some((source) => source.id === current)) return current;
        return (detail.sources.find((source) => source.kind === 'angle') ?? detail.sources[0])?.id ?? '';
      });
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [id]);

  const selected = episode?.sources.find((source) => source.id === selectedId) ?? null;
  const canReingest = episode?.status === 'pending' || episode?.status === 'failed';

  const reingest = async () => {
    setSaving(true);
    setFormError(null);
    try {
      const updated = await api.ingestEpisode(id, serverPath.trim() || null);
      setEpisode(updated);
      setSelectedId(updated.sources[0]?.id ?? '');
      setOpen(false);
      setServerPath('');
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Re-ingest failed.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <PageLayout
      title={episode?.title || 'Episode'}
      subtitle={
        episode ? (
          <span className="inline-flex items-center gap-2">
            <StatusBadge status={episode.status} toneMap={EPISODE_TONES} />
            <span>{formatDuration(episode.duration_s)}</span>
            <span>·</span>
            <span>{episode.sources.length} source(s)</span>
          </span>
        ) : id || 'Unknown episode'
      }
      maxWidth="xl"
      icon={<Film className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: 'Show', to: episode ? `/shows/${episode.show_id}` : '/shows' },
            { label: episode?.title || id || 'Episode' },
          ]}
        />
      }
      actions={
        <>
          {canReingest ? (
            <Button variant="secondary" onClick={() => setOpen(true)}>
              Re-ingest
            </Button>
          ) : null}
          <Link className="text-sm text-accent-600 hover:underline" to={`/episodes/${id}/mapping`}>
            <Scissors className="mr-1 inline" size={15} /> Mapping
          </Link>
        </>
      }
    >
      {loading ? (
        <Loading label="Loading episode…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : episode ? (
        <>
          <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <Card variant="bordered" padding="none">
              <CardHeader title="Playback" description="The selected angle or microphone." />
              <CardBody>
                {selected ? (
                  <div className="space-y-3">
                    {isVideoSource(selected) ? (
                      <video
                        key={selected.id}
                        className="aspect-video w-full rounded-lg bg-overlay-scrim"
                        controls
                        preload="metadata"
                        src={api.mediaUrl(episode.id, selected.id)}
                      />
                    ) : (
                      <div className="rounded-lg border border-border bg-bg-inset p-6">
                        <audio
                          key={selected.id}
                          className="w-full"
                          controls
                          preload="metadata"
                          src={api.mediaUrl(episode.id, selected.id)}
                        />
                      </div>
                    )}
                    <div className="text-sm text-fg-muted">
                      <span className="font-medium text-fg">{selected.key}</span> · {selected.kind} ·{' '}
                      {sourceDetail(selected)}
                    </div>
                  </div>
                ) : (
                  <EmptyState
                    title="Nothing to play yet"
                    description="Ingest a bundle to create angle and microphone sources."
                    icon={<Film size={28} />}
                  />
                )}
              </CardBody>
            </Card>

            <Card variant="bordered" padding="none">
              <CardHeader title="Sources" description="Angles and microphones in this episode." />
              <CardBody>
                {episode.sources.length === 0 ? (
                  <EmptyState
                    title="No sources"
                    description="Re-ingest the episode to probe and register its files."
                  />
                ) : (
                  <div className="space-y-2">
                    {episode.sources.map((source) => (
                      <SourceButton
                        key={source.id}
                        source={source}
                        selected={source.id === selectedId}
                        onSelect={() => setSelectedId(source.id)}
                      />
                    ))}
                  </div>
                )}
              </CardBody>
            </Card>
          </div>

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
        </>
      ) : null}

      <Dialog
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          if (!next) {
            setServerPath('');
            setFormError(null);
          }
        }}
        title="Re-ingest episode"
        description="Probe and hash the bundle again. Leave the path empty to re-read the stored episode folder."
        footer={
          <>
            <Button variant="secondary" onClick={() => setOpen(false)}>
              Cancel
            </Button>
            <Button onClick={() => void reingest()} loading={saving}>
              Re-ingest
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <Field
            label="Server path"
            hint="Optional for an episode that already has stored sources and a manifest."
          >
            <Input
              value={serverPath}
              onChange={(event) => setServerPath(event.target.value)}
              placeholder="shows/morning-show/episode-12"
            />
          </Field>
          {formError ? (
            <p role="alert" className="text-sm text-danger-700">
              {formError}
            </p>
          ) : null}
        </div>
      </Dialog>
    </PageLayout>
  );
}

interface SourceButtonProps {
  source: Source;
  selected: boolean;
  onSelect: () => void;
}

function SourceButton({ source, selected, onSelect }: SourceButtonProps) {
  return (
    <button
      type="button"
      onClick={onSelect}
      className={cn(
        'w-full rounded-lg border px-3 py-2 text-left transition-colors',
        selected
          ? 'border-accent-500 bg-accent-500/10'
          : 'border-border hover:border-accent-500',
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate text-sm font-medium text-fg">{source.key}</span>
        <StatusBadge status={source.kind} toneMap={{ angle: 'info', mic: 'neutral', mixed: 'warning' }} />
      </div>
      <p className="mt-0.5 text-xs text-fg-muted">{sourceDetail(source)}</p>
    </button>
  );
}
