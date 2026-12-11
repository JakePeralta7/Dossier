import { useEffect, useRef, useState, type MouseEvent } from 'react';
import { ArrowLeft } from 'lucide-react';
import { Link, useParams } from 'react-router-dom';
import { Alert, Button } from '@ui';
import { api } from '../../api/client';
import { isEpisodeUuid } from '../../api/format';
import { useEditorSession, type EditorSessionState } from './useEditorSession';

const INVALID_EPISODE_MESSAGE =
  'This link does not point to a valid episode. Open the editor from an episode in Dossier.';

const LEAVE_UNSAVED_MESSAGE =
  'Unsaved changes in the editor will be lost. Leave the editor anyway?';

const REOPEN_UNSAVED_MESSAGE =
  'Unsaved changes in the editor will be discarded. Reopen the editor anyway?';

/**
 * States reachable only after `filmcraft:ready`: the ready wait resolves
 * into importing/opening-project, then editing and its downstream states.
 * `failed` is deliberately excluded — it is reachable before ready (session
 * creation, ready timeout) as well as after it.
 */
const READY_STATES: ReadonlySet<EditorSessionState> = new Set([
  'importing',
  'opening-project',
  'editing',
  'saved',
  'stale',
  'expired',
]);

function reopenLabel(state: EditorSessionState): string {
  switch (state) {
    case 'saved':
      return 'Reopen editor to load the newest revision';
    case 'stale':
      return 'Reopen editor to load the newest revision. Unsaved changes in the editor will be discarded.';
    case 'expired':
      return 'Reopen editor to start a new session and try again';
    case 'failed':
      return 'Reopen editor to try opening the editor again';
    default:
      return 'Reopen editor';
  }
}

/**
 * Full-viewport FilmCraft editor outside the app shell: one quiet projection
 * rail over the editor iframe, with flush error/warning strips spliced
 * directly under it. The session hook owns the bridge (including its
 * `beforeunload` dirty guard); this page adds the in-app back-link
 * confirmation and the popstate guard below, which declarative
 * `BrowserRouter` cannot block natively.
 */
export function EditorPage() {
  const { id = '' } = useParams<{ id: string }>();
  const episodeId = id;
  const isValidEpisodeId = isEpisodeUuid(episodeId);
  // A malformed id never reaches the API: the hook is parked on `null` (it
  // POSTs nothing for a missing id) and the label fetch below is skipped.
  const session = useEditorSession(isValidEpisodeId ? episodeId : null);
  const [episodeTitle, setEpisodeTitle] = useState<string | null>(null);
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const dirtyRef = useRef(session.dirty);
  // The editor URL as of the last committed episode, captured before any
  // popstate moves the browser URL away from it (see the guard below).
  const currentUrlRef = useRef(window.location.href);
  const allowNextPopStateRef = useRef(false);

  useEffect(() => {
    dirtyRef.current = session.dirty;
  }, [session.dirty]);

  useEffect(() => {
    currentUrlRef.current = window.location.href;
  }, [episodeId]);

  // This route is outside AppShell/useRouteChrome, so move keyboard/SR focus
  // to the sr-only heading on entry only.
  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
  }, []);

  // Browser Back/Forward bypasses both the back-link confirmation and
  // `beforeunload`: while dirty, re-push the editor URL to stay, confirm,
  // and only then navigate back once — the confirming navigation's own
  // popstate is let through by the suppress flag.
  useEffect(() => {
    const onPopState = () => {
      if (allowNextPopStateRef.current) {
        allowNextPopStateRef.current = false;
        return;
      }
      if (!dirtyRef.current) return;
      window.history.pushState(null, '', currentUrlRef.current);
      if (window.confirm(LEAVE_UNSAVED_MESSAGE)) {
        allowNextPopStateRef.current = true;
        window.history.back();
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // Fade the iframe in once per generation, only after that generation's
  // editor has signalled ready (the latch effect below). The latch is keyed
  // by generation (episode + iframeKey), so reopening or changing episode
  // mismatches until the new generation leaves `waiting`, while a later
  // `failed` keeps the latch (and the class) instead of removing it. The
  // reset effect is declared after the latch so that, on the commit where
  // the generation changes, the reset wins over a latch read from the
  // previous snapshot.
  const generationKey = `${episodeId}:${session.iframeKey}`;
  const [readyGeneration, setReadyGeneration] = useState<string | null>(null);
  const previousGenerationRef = useRef(generationKey);

  useEffect(() => {
    if (READY_STATES.has(session.state)) {
      setReadyGeneration(generationKey);
    }
  }, [generationKey, session.state]);

  useEffect(() => {
    if (previousGenerationRef.current !== generationKey) {
      previousGenerationRef.current = generationKey;
      setReadyGeneration(null);
    }
  }, [generationKey]);

  const editorReady = readyGeneration === generationKey;

  useEffect(() => {
    if (!isValidEpisodeId) {
      setEpisodeTitle(null);
      return undefined;
    }
    let alive = true;
    setEpisodeTitle(null);
    api
      .getEpisode(episodeId)
      .then((detail) => {
        if (!alive) return;
        setEpisodeTitle(detail.title?.trim() ? detail.title : null);
      })
      .catch(() => {
        if (alive) setEpisodeTitle(null);
      });
    return () => {
      alive = false;
    };
  }, [episodeId, isValidEpisodeId]);

  const backLabel = episodeTitle ? `Back to ${episodeTitle}` : 'Back to episode';

  // This route lives outside AppShell/useRouteChrome, so the tab title is
  // owned here. It falls back to a plain "Editor" — never a bare UUID.
  useEffect(() => {
    document.title = episodeTitle ? `Editor — ${episodeTitle}` : 'Editor';
  }, [episodeTitle]);

  const handleBackClick = (event: MouseEvent<HTMLAnchorElement>) => {
    if (!session.dirty) return;
    // Modified clicks open a new tab; they are not an in-app departure.
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!window.confirm(LEAVE_UNSAVED_MESSAGE)) {
      event.preventDefault();
    }
  };

  const handleReopenClick = () => {
    if (session.dirty && !window.confirm(REOPEN_UNSAVED_MESSAGE)) return;
    session.reopen();
  };

  const canReopen = isValidEpisodeId && session.canReopen;
  const renderReopenButton = () =>
    canReopen ? (
      <Button
        type="button"
        variant="secondary"
        size="sm"
        onClick={handleReopenClick}
        aria-label={reopenLabel(session.state)}
      >
        Reopen editor
      </Button>
    ) : null;

  const statusText = isValidEpisodeId ? session.statusText : INVALID_EPISODE_MESSAGE;

  return (
    <div className="flex h-dvh flex-col bg-bg-app text-fg">
      <header className="relative flex items-center gap-4 border-b border-border bg-bg-surface px-page-x py-2">
        {isValidEpisodeId && session.dirty ? (
          <span aria-hidden="true" className="absolute inset-y-0 left-0 w-1 bg-accent-500" />
        ) : null}
        <h1 ref={headingRef} tabIndex={-1} className="sr-only">
          Editor
        </h1>
        <Link
          to={`/episodes/${episodeId}`}
          onClick={handleBackClick}
          className="flex min-w-0 shrink items-center gap-1.5 rounded-sm text-sm font-semibold text-fg hover:underline"
        >
          <ArrowLeft aria-hidden="true" className="shrink-0" size={16} />
          <span className="truncate">{backLabel}</span>
        </Link>
        <p aria-live="polite" className="min-w-0 flex-1 truncate text-sm text-fg-muted">
          {statusText}
        </p>
        {isValidEpisodeId && session.dirty ? (
          <span className="shrink-0 text-sm font-medium text-accent-600">Unsaved changes</span>
        ) : null}
        {canReopen ? <span className="shrink-0">{renderReopenButton()}</span> : null}
      </header>

      {!isValidEpisodeId ? (
        <Alert flush variant="error" role="alert">
          {INVALID_EPISODE_MESSAGE}
        </Alert>
      ) : (
        <>
          {session.error ? (
            <Alert flush variant="error" role="alert">
              <span className="flex flex-wrap items-center gap-x-3 gap-y-2">
                <span>{session.error}</span>
                {renderReopenButton()}
              </span>
            </Alert>
          ) : null}
          {session.warnings.map((warning, index) => (
            <Alert flush variant="warning" role="status" key={`${index}-${warning}`}>
              {warning}
            </Alert>
          ))}
        </>
      )}

      <main className="min-h-0 flex-1 bg-bg-muted">
        {isValidEpisodeId ? (
          <iframe
            key={generationKey}
            ref={session.iframeRef}
            src={session.iframeSrc}
            title={episodeTitle ? `FilmCraft editor — ${episodeTitle}` : 'FilmCraft editor'}
            allow="fullscreen; clipboard-read; clipboard-write"
            allowFullScreen
            className={`h-full w-full border-0${editorReady ? ' animate-fade-in' : ''}`}
          />
        ) : null}
      </main>
    </div>
  );
}
