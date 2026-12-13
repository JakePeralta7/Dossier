import { Alert, Breadcrumbs, Button, ConfirmDialog } from "@ui";
import { ArrowLeft } from "lucide-react";
import { type MouseEvent, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../../api/client";
import { isEpisodeUuid } from "../../api/format";
import type { EpisodeDetail } from "../../api/types";
import { formatBytes } from "./hostLogic";
import { type EditorSessionState, useEditorSession } from "./useEditorSession";

const INVALID_EPISODE_MESSAGE =
  "This link does not point to a valid episode. Open the editor from an episode in Dossier.";

const LEAVE_TITLE = "Leave the editor?";
const LEAVE_UNSAVED_MESSAGE =
  "Unsaved changes in the editor will be lost. Leave the editor anyway?";

const REOPEN_TITLE = "Reopen the editor?";

const REOPEN_UNSAVED_MESSAGE =
  "Unsaved changes in the editor will be discarded. Reopen the editor anyway?";

/**
 * States reachable only after `filmcraft:ready`: the ready wait resolves
 * into importing/opening-project, then editing and its downstream states.
 * `failed` is deliberately excluded — it is reachable before ready (session
 * creation, ready timeout) as well as after it.
 */
const READY_STATES: ReadonlySet<EditorSessionState> = new Set([
  "importing",
  "opening-project",
  "editing",
  "saved",
  "stale",
  "expired",
]);

/**
 * States whose session base still matches the head, so the desktop bundle can
 * be built. After a save (or a rejected one) the head moved on and the route
 * answers 409, so the action is withdrawn instead of offering a broken link.
 */
const BUNDLE_STATES: ReadonlySet<EditorSessionState> = new Set([
  "opening",
  "waiting",
  "importing",
  "opening-project",
  "editing",
]);

function reopenLabel(state: EditorSessionState, dirty: boolean): string {
  switch (state) {
    case "saved":
      return dirty
        ? "Reopen editor to load the newest revision. Unsaved changes in the editor will be discarded."
        : "Reopen editor to load the newest revision";
    case "stale":
      return "Reopen editor to load the newest revision. Unsaved changes in the editor will be discarded.";
    case "expired":
      return "Reopen editor to start a new session and try again";
    case "failed":
      return "Reopen editor to try opening the editor again";
    default:
      return "Reopen editor";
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
/** A pending unsaved-changes decision, held until the dialog is answered. */
interface PendingConfirm {
  title: string;
  message: string;
  confirmLabel: string;
  onConfirm: () => void;
}

export function EditorPage() {
  const { id = "" } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const episodeId = id;
  const isValidEpisodeId = isEpisodeUuid(episodeId);
  // A malformed id never reaches the API: the hook is parked on `null` (it
  // POSTs nothing for a missing id) and the label fetch below is skipped.
  const session = useEditorSession(isValidEpisodeId ? episodeId : null);
  const [episodeDetail, setEpisodeDetail] = useState<EpisodeDetail | null>(null);
  const [editJobBusy, setEditJobBusy] = useState<string | null>(null);
  const [editJobNote, setEditJobNote] = useState<string | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null);
  const episodeTitle = episodeDetail?.title?.trim() ? episodeDetail.title : null;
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
      window.history.pushState(null, "", currentUrlRef.current);
      setPendingConfirm({
        title: LEAVE_TITLE,
        message: LEAVE_UNSAVED_MESSAGE,
        confirmLabel: "Discard changes",
        onConfirm: () => {
          allowNextPopStateRef.current = true;
          window.history.back();
        },
      });
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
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
      setEpisodeDetail(null);
      return undefined;
    }
    let alive = true;
    setEpisodeDetail(null);
    api
      .getEpisode(episodeId)
      .then((detail) => {
        if (!alive) return;
        setEpisodeDetail(detail);
      })
      .catch(() => {
        if (alive) setEpisodeDetail(null);
      });
    return () => {
      alive = false;
    };
  }, [episodeId, isValidEpisodeId]);

  const backLabel = episodeTitle ? `Back to ${episodeTitle}` : "Back to episode";

  // This route lives outside AppShell/useRouteChrome, so the tab title is
  // owned here. It falls back to a plain "Editor" — never a bare UUID.
  useEffect(() => {
    document.title = episodeTitle ? `Editor — ${episodeTitle}` : "Editor";
  }, [episodeTitle]);

  const handleBackClick = (event: MouseEvent<HTMLAnchorElement>) => {
    if (!session.dirty) return;
    // Modified clicks open a new tab; they are not an in-app departure.
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    setPendingConfirm({
      title: LEAVE_TITLE,
      message: LEAVE_UNSAVED_MESSAGE,
      confirmLabel: "Discard changes",
      onConfirm: () => navigate(`/episodes/${episodeId}`),
    });
  };

  const handleReopenClick = () => {
    if (!session.dirty) {
      session.reopen();
      return;
    }
    setPendingConfirm({
      title: REOPEN_TITLE,
      message: REOPEN_UNSAVED_MESSAGE,
      confirmLabel: "Discard changes and reopen",
      onConfirm: () => session.reopen(),
    });
  };

  const canQueueEditJobs =
    isValidEpisodeId && (session.state === "editing" || session.state === "saved");

  const queueEditJob = async (kind: "filmcraft_render" | "filmcraft_export") => {
    setEditJobBusy(kind);
    setEditJobNote(null);
    try {
      const page = await api.listEditRevisions(episodeId, 1);
      const revision = page.items[0]?.revision;
      if (!revision) {
        throw new Error("Save the project in the editor first, then queue this job.");
      }
      await api.enqueueJob(kind, episodeId, { revision });
      setEditJobNote(
        kind === "filmcraft_render"
          ? "Rendering stills queued — track it in Jobs."
          : "Export queued — track it in Jobs.",
      );
    } catch (err) {
      setEditJobNote(err instanceof Error ? err.message : "Could not queue the job.");
    } finally {
      setEditJobBusy(null);
    }
  };

  // The bundle is offered as soon as the session states its size: the download
  // reads the head project and the stored masters, not the running editor.
  const bundle = isValidEpisodeId && BUNDLE_STATES.has(session.state) ? session.bundle : null;
  const bundleLabel = bundle
    ? `Download for desktop editing (${formatBytes(bundle.sizeBytes)})`
    : "";
  const bundleHint = bundle
    ? `The head project plus ${bundle.files === 1 ? "1 file" : `${bundle.files} files`} ` +
      `(${formatBytes(bundle.sizeBytes)}) for the official FilmCraft desktop app. ` +
      "Re-upload the .fcproj to save a new revision; renders stay on the server."
    : "";

  const canReopen = isValidEpisodeId && session.canReopen;
  const renderReopenButton = () =>
    canReopen ? (
      <Button
        type="button"
        variant="secondary"
        size="sm"
        onClick={handleReopenClick}
        aria-label={reopenLabel(session.state, session.dirty)}
      >
        Reopen editor
      </Button>
    ) : null;

  // The invalid-episode Alert below carries the message; the rail status
  // line stays empty so the sentence is not rendered twice.
  const statusText = isValidEpisodeId ? session.statusText : "";

  // Full location trail, mirroring the episode page. While the editor is
  // dirty the crumbs render as plain text (no links) so the guarded
  // back-link above stays the only way out; links return when clean.
  const trailLinks = !session.dirty;
  const breadcrumbItems = isValidEpisodeId
    ? [
        { label: "Shows", to: trailLinks ? "/shows" : undefined },
        {
          label: episodeDetail?.show_name ?? "Show",
          to: trailLinks
            ? episodeDetail
              ? `/shows/${episodeDetail.show_id}`
              : "/shows"
            : undefined,
        },
        {
          label: episodeDetail?.season_name ?? "Needs season",
          to: trailLinks
            ? episodeDetail
              ? `/shows/${episodeDetail.show_id}`
              : "/shows"
            : undefined,
        },
        {
          label: episodeTitle ?? "Episode",
          to: trailLinks ? `/episodes/${episodeId}` : undefined,
        },
        { label: "Editor" },
      ]
    : [{ label: "Shows", to: "/shows" }, { label: "Editor" }];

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
        {canReopen ? <span className="shrink-0">{renderReopenButton()}</span> : null}
        {bundle ? (
          <span className="shrink-0">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              title={bundleHint}
              onClick={session.downloadBundle}
            >
              {bundleLabel}
            </Button>
          </span>
        ) : null}
        {canQueueEditJobs ? (
          <span className="flex shrink-0 items-center gap-2">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={editJobBusy !== null}
              onClick={() => void queueEditJob("filmcraft_render")}
            >
              Render stills
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={editJobBusy !== null}
              onClick={() => void queueEditJob("filmcraft_export")}
            >
              Export video
            </Button>
          </span>
        ) : null}
        {editJobNote ? (
          <span role="status" className="shrink-0 truncate text-sm text-fg-muted">
            {editJobNote}
          </span>
        ) : null}
      </header>
      <div className="border-b border-border bg-bg-surface px-page-x py-1.5">
        <Breadcrumbs items={breadcrumbItems} />
      </div>

      {!isValidEpisodeId ? (
        <Alert flush variant="error" role="alert">
          {INVALID_EPISODE_MESSAGE}
        </Alert>
      ) : (
        <>
          {session.error ? (
            <Alert flush variant="error" role="alert">
              {session.error}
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
            title={episodeTitle ? `FilmCraft editor — ${episodeTitle}` : "FilmCraft editor"}
            allow="fullscreen; clipboard-read; clipboard-write"
            allowFullScreen
            className={`h-full w-full border-0${editorReady ? " animate-fade-in" : ""}`}
          />
        ) : null}
      </main>

      <ConfirmDialog
        open={pendingConfirm !== null}
        title={pendingConfirm?.title ?? LEAVE_TITLE}
        description={pendingConfirm?.message}
        confirmLabel={pendingConfirm?.confirmLabel ?? "Discard changes"}
        cancelLabel="Keep editing"
        onConfirm={() => {
          const pending = pendingConfirm;
          setPendingConfirm(null);
          pending?.onConfirm();
        }}
        onCancel={() => setPendingConfirm(null)}
        onOpenChange={(open) => {
          if (!open) setPendingConfirm(null);
        }}
      />
    </div>
  );
}
