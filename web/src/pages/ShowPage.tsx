import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  ArrowLeft,
  Clapperboard,
  Download,
  ExternalLink,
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
  Select,
  StatusBadge,
  TabItem,
  TabList,
  TabPanel,
  Tabs,
  type BadgeVariant,
} from '@ui';
import { api } from '../api/client';
import type {
  Episode,
  OperatorSettings,
  ShowDetail,
  StorageEntry,
  StorageRoot,
} from '../api/types';
import { formatDuration } from '../api/format';
import { ResourcesPanel } from '../features/resources/ResourcesPanel';

const EPISODE_TONES: Record<string, BadgeVariant> = {
  pending: 'neutral',
  ingesting: 'warning',
  ready: 'success',
  failed: 'danger',
};

/**
 * The FilmCraft host page is published beside the API (compose maps it to
 * 8001). The host name comes from the page the operator is already on, so no
 * new setting is needed. `location.hostname` already brackets an IPv6 literal
 * (`[::1]`), so strip the brackets before deciding whether to add them back.
 */
export function editorUrl(episodeId: string, hostname = window.location.hostname): string {
  const bare = hostname.replace(/^\[|\]$/g, '');
  const host = bare.includes(':') ? `[${bare}]` : bare;
  return `http://${host}:8001/host/?episode=${encodeURIComponent(episodeId)}`;
}

export function ShowPage() {
  const { id = '' } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [show, setShow] = useState<ShowDetail | null>(null);
  const [episodes, setEpisodes] = useState<Episode[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  const [open, setOpen] = useState(false);
  const [title, setTitle] = useState('');
  const [folderPath, setFolderPath] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [roots, setRoots] = useState<StorageRoot[]>([]);
  const [root, setRoot] = useState('');
  const [entries, setEntries] = useState<StorageEntry[]>([]);
  const [browseError, setBrowseError] = useState<string | null>(null);
  const [uploadCap, setUploadCap] = useState<OperatorSettings | null>(null);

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
      setFolderPath('');
      setFiles([]);
      setFormError(null);
      setBrowseError(null);
    }
  };

  useEffect(() => {
    if (!open || roots.length > 0) return;
    void api
      .listStorageRoots()
      .then(setRoots)
      .catch(() => setRoots([]));
  }, [open, roots.length]);

  // Upload-cap hint is best-effort: fetched when the dialog opens, hidden on
  // any failure, and never blocks choosing files.
  useEffect(() => {
    if (!open) return;
    let alive = true;
    api
      .operatorSettings()
      .then((facts) => {
        if (alive) setUploadCap(facts);
      })
      .catch(() => {
        if (alive) setUploadCap(null);
      });
    return () => {
      alive = false;
    };
  }, [open]);

  const browse = async (rootName: string, path: string) => {
    if (!rootName) return;
    setBrowseError(null);
    try {
      setEntries(await api.browseStorageRoot(rootName, path));
    } catch (err) {
      setEntries([]);
      setBrowseError(err instanceof Error ? err.message : 'Could not read that folder.');
    }
  };

  const chooseRoot = async (value: string) => {
    setRoot(value);
    setFolderPath('');
    setEntries([]);
    // Upload and root import are alternatives: choosing a root clears files.
    if (value) setFiles([]);
    if (value) await browse(value, '');
  };

  const chooseFiles = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(event.target.files ?? []);
    if (picked.length > 0) {
      setFiles(picked);
      // Upload and root import are alternatives: choosing files clears the root.
      setRoot('');
      setFolderPath('');
      setEntries([]);
    }
    event.target.value = '';
  };

  const submit = async () => {
    setFormError(null);
    if (files.length === 0 && !folderPath.trim()) {
      setFormError(
        root
          ? 'Open or enter a folder on the selected storage root.'
          : roots.length > 0
            ? 'Choose files to upload, or pick a folder on a storage root.'
            : 'Choose files or a folder to upload.',
      );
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
              source_path: folderPath.trim(),
              storage_root: root,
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
        <Tabs defaultActiveTab="episodes" label="Show sections">
          <TabList>
            <TabItem id="episodes">Episodes</TabItem>
            <TabItem id="resources">Resources</TabItem>
          </TabList>
          <TabPanel id="episodes">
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
                      description="Upload a bundle of angles and microphones, or import one from a storage root."
                      action={
                        <Button onClick={() => setOpen(true)}>
                          <Plus size={16} /> Add an episode
                        </Button>
                      }
                    />
                  ) : (
                    <div className="space-y-2">
                      {episodes.map((episode) => (
                        <div
                          key={episode.id}
                          className="flex items-center justify-between gap-3 rounded-lg border border-border px-4 py-3 transition-colors hover:border-accent-500"
                        >
                          <Link to={`/episodes/${episode.id}`} className="min-w-0 flex-1">
                            <p className="truncate font-medium text-fg">
                              {episode.title || 'Untitled episode'}
                            </p>
                            <p className="text-xs text-fg-muted">
                              {formatDuration(episode.duration_s)}
                            </p>
                          </Link>
                          <div className="flex shrink-0 items-center gap-3">
                            <StatusBadge status={episode.status} toneMap={EPISODE_TONES} />
                            <Button asChild variant="secondary" size="sm">
                              <a
                                href={editorUrl(episode.id)}
                                target="_blank"
                                rel="noopener noreferrer"
                              >
                                <ExternalLink size={15} /> Open in editor
                              </a>
                            </Button>
                          </div>
                        </div>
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
                  <p className="text-sm text-fg-muted">
                    People, voiceprints, seats and consent are managed in the roster.
                  </p>
                </CardBody>
              </Card>
            </div>
          </TabPanel>
          <TabPanel id="resources" keepMounted={false}>
            <ResourcesPanel showId={id} />
          </TabPanel>
        </Tabs>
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
        description="Upload the camera angles and microphone files, or import a bundle from a mounted storage root."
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
            {uploadCap &&
            Number.isFinite(uploadCap.upload_max_bytes) &&
            Number.isFinite(uploadCap.upload_max_files) ? (
              <p className="text-xs text-fg-faint">
                Up to {(uploadCap.upload_max_bytes / 1024 ** 3).toFixed(1)} GiB per upload, up
                to {uploadCap.upload_max_files} files.
              </p>
            ) : null}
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

          {roots.length > 0 ? (
            <div className="space-y-3">
              <Field
                label="Storage root"
                hint="Read-only SMB or S3 folders mounted into Dossier. On ingest the masters are copied into the S3 bucket; the mount is only the import source and is never written to."
              >
                <Select
                  value={root}
                  onChange={(event) => void chooseRoot(event.target.value)}
                >
                  <option value="">Choose a storage root…</option>
                  {roots.map((item) => (
                    <option key={item.name} value={item.name}>
                      {item.name} ({item.kind})
                    </option>
                  ))}
                </Select>
              </Field>

              {root ? (
                <>
                  <Field
                    label="Folder on the storage root"
                    hint="Pick the episode folder. Dossier will detect the angles and speaker tracks."
                  >
                    <div className="flex gap-2">
                      <Input
                        value={folderPath}
                        onChange={(event) => setFolderPath(event.target.value)}
                        placeholder="Podcasts/Pottercast/S7/E10"
                      />
                      <Button
                        type="button"
                        variant="secondary"
                        onClick={() => void browse(root, folderPath)}
                      >
                        Browse
                      </Button>
                    </div>
                  </Field>

                  <div className="rounded-lg border border-border bg-bg-inset">
                    <div className="flex items-center justify-between border-b border-border px-3 py-2 text-xs text-fg-muted">
                      <span className="truncate">/{folderPath}</span>
                      {folderPath ? (
                        <button
                          type="button"
                          className="text-accent-600 hover:underline"
                          onClick={() => {
                            const parent = folderPath.split('/').slice(0, -1).join('/');
                            setFolderPath(parent);
                            void browse(root, parent);
                          }}
                        >
                          Up
                        </button>
                      ) : null}
                    </div>
                    <div className="max-h-44 overflow-auto p-1">
                      {browseError ? (
                        <p className="p-2 text-xs text-danger-700">{browseError}</p>
                      ) : entries.length === 0 ? (
                        <p className="p-2 text-xs text-fg-subtle">No media folders here.</p>
                      ) : (
                        entries
                          .filter((entry) => entry.is_dir)
                          .map((entry) => (
                            <button
                              key={entry.path}
                              type="button"
                              className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-sm text-fg hover:bg-bg-muted"
                              onClick={() => {
                                setFolderPath(entry.path);
                                void browse(root, entry.path);
                              }}
                            >
                              <span className="truncate">{entry.name}</span>
                              <span className="text-xs text-fg-subtle">folder</span>
                            </button>
                          ))
                      )}
                    </div>
                  </div>
                </>
              ) : null}
            </div>
          ) : null}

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
