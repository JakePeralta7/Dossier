import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  ArrowLeft,
  Clapperboard,
  Download,
  FileUp,
  FolderOpen,
  Plus,
} from 'lucide-react';
import { Link, useNavigate, useParams } from 'react-router-dom';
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
  type BadgeVariant,
} from '@ui';
import { api } from '../api/client';
import type { Episode, ShowDetail } from '../api/types';
import { formatDuration } from '../api/format';

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: 'neutral',
  ingesting: 'warning',
  ready: 'success',
  failed: 'danger',
};

export function ShowPage() {
  const { id = '' } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [show, setShow] = useState<ShowDetail | null>(null);
  const [episodes, setEpisodes] = useState<Episode[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  const [open, setOpen] = useState(false);
  const [title, setTitle] = useState('');
  const [serverPath, setServerPath] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  const load = async () => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const [detail, page] = await Promise.all([
        api.getShow(id),
        api.listEpisodes(id),
      ]);
      setShow(detail);
      setEpisodes(page.items);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, [id]);

  useEffect(() => {
    folderInputRef.current?.setAttribute('webkitdirectory', '');
    folderInputRef.current?.setAttribute('directory', '');
  }, []);

  const exportToPensieve = async () => {
    setExportNote(null);
    setExporting(true);
    try {
      const job = await api.exportShowPensieve(id);
      setExportNote(`Pensieve export queued (job ${job.id.slice(0, 8)}).`);
    } catch (err) {
      setExportNote(err instanceof Error ? err.message : 'Export failed.');
    } finally {
      setExporting(false);
    }
  };

  const closeDialog = (next: boolean) => {
    setOpen(next);
    if (!next) {
      setTitle('');
      setServerPath('');
      setFiles([]);
      setFormError(null);
    }
  };

  const chooseFiles = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(event.target.files ?? []);
    if (picked.length > 0) setFiles(picked);
    event.target.value = '';
  };

  const submit = async () => {
    setFormError(null);
    if (files.length === 0 && !serverPath.trim()) {
      setFormError('Choose files, a folder, or enter a server path.');
      return;
    }
    setSaving(true);
    try {
      const episode =
        files.length > 0
          ? await api.uploadEpisode(id, {
              title: title.trim(),
              files,
              paths: files.map((file) => file.webkitRelativePath || file.name),
            })
          : await api.createEpisode(id, {
              title: title.trim(),
              source_path: serverPath.trim(),
            });
      closeDialog(false);
      await load();
      navigate(`/episodes/${episode.id}`);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Ingest failed.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <PageLayout
      title={show?.name ?? 'Show'}
      subtitle={show ? `Language ${show.language.toUpperCase()}` : id || 'Unknown show'}
      icon={<Clapperboard className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={[
            { label: 'Shows', to: '/shows' },
            { label: show?.name ?? id ?? 'Show' },
          ]}
        />
      }
      actions={
        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            onClick={() => void exportToPensieve()}
            loading={exporting}
          >
            <Download size={16} /> Export to Pensieve
          </Button>
          <Button onClick={() => setOpen(true)}>
            <Plus size={16} /> New episode
          </Button>
        </div>
      }
    >
      {loading ? (
        <Loading label="Loading show…" />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void load()} />
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card variant="bordered" padding="none" className="lg:col-span-2">
            <CardHeader
              title="Episodes"
              description="Masters ingested into this show."
              actions={<span className="text-sm text-fg-muted">{episodes.length} total</span>}
            />
            <CardBody>
              {episodes.length === 0 ? (
                <EmptyState
                  title="No episodes"
                  description="Upload a bundle of angles and microphones, or ingest a server path."
                  action={
                    <Button onClick={() => setOpen(true)}>
                      <Plus size={16} /> Add an episode
                    </Button>
                  }
                />
              ) : (
                <div className="space-y-2">
                  {episodes.map((episode) => (
                    <Link
                      key={episode.id}
                      to={`/episodes/${episode.id}`}
                      className="flex items-center justify-between gap-3 rounded-lg border border-border px-4 py-3 transition-colors hover:border-accent-500"
                    >
                      <div className="min-w-0">
                        <p className="truncate font-medium text-fg">
                          {episode.title || 'Untitled episode'}
                        </p>
                        <p className="text-xs text-fg-muted">
                          {formatDuration(episode.duration_s)}
                        </p>
                      </div>
                      <StatusBadge status={episode.status} toneMap={EPISODE_TONES} />
                    </Link>
                  ))}
                </div>
              )}
            </CardBody>
          </Card>

          <Card variant="bordered" padding="none">
            <CardHeader
              title="Roster"
              description="People, voiceprints, seats and consent."
              actions={
                <Link className="text-sm text-accent-600 hover:underline" to={`/shows/${id}/people`}>
                  Open roster
                </Link>
              }
            />
            <CardBody>
              <EmptyState title="Roster editor" description="People and seats are managed with the roster in M4." />
            </CardBody>
          </Card>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        multiple
        className="sr-only"
        onChange={chooseFiles}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        onChange={chooseFiles}
      />

      <Dialog
        open={open}
        onOpenChange={closeDialog}
        title="New episode"
        description="Upload the camera angles and microphone files, or point at a bundle already on the server."
        maxWidth="max-w-2xl"
        footer={
          <>
            <Button variant="secondary" onClick={() => closeDialog(false)}>
              Cancel
            </Button>
            <Button onClick={() => void submit()} loading={saving}>
              Ingest episode
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <Field label="Title" hint="Optional; defaults to the bundle or file name.">
            <Input
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="Episode 12"
            />
          </Field>

          <div className="space-y-2">
            <p className="text-sm font-medium text-fg">Upload</p>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <FileUp size={15} /> Choose files
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => folderInputRef.current?.click()}
              >
                <FolderOpen size={15} /> Choose folder
              </Button>
            </div>
            {files.length > 0 ? (
              <div className="rounded-md border border-border bg-bg-inset p-3 text-xs text-fg-muted">
                <p className="font-medium text-fg">{files.length} file(s) selected</p>
                <ul className="mt-1 space-y-0.5">
                  {files.slice(0, 6).map((file) => (
                    <li key={`${file.webkitRelativePath}-${file.name}`} className="truncate">
                      {file.webkitRelativePath || file.name}
                    </li>
                  ))}
                  {files.length > 6 ? <li>…and {files.length - 6} more</li> : null}
                </ul>
              </div>
            ) : (
              <p className="text-xs text-fg-faint">
                Folder uploads keep their <code>angles/</code> and <code>audio/</code> layout.
              </p>
            )}
          </div>

          <div className="space-y-2">
            <Field
              label="Server path"
              hint="A bundle or single file under the configured datasets directory."
            >
              <Input
                value={serverPath}
                onChange={(event) => setServerPath(event.target.value)}
                placeholder="shows/morning-show/episode-12"
              />
            </Field>
          </div>

          {formError ? (
            <p role="alert" className="text-sm text-danger-700">
              {formError}
            </p>
          ) : null}
        </div>
      </Dialog>

      {exportNote ? (
        <p role="status" className="mt-4 text-sm text-fg-muted">
          {exportNote}
        </p>
      ) : null}

      <Link
        className="mt-6 inline-flex items-center gap-1.5 text-sm text-fg-muted hover:text-fg"
        to="/shows"
      >
        <ArrowLeft size={15} /> Back to shows
      </Link>
    </PageLayout>
  );
}
