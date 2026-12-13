import { type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { isEpisodeUuid } from "../../api/format";
import type { EditBundle, EditSession } from "../../api/types";
import {
  collectImports,
  formatBytes,
  friendlyEditorFileName,
  isProjectSave,
  mastersNotice,
  missingMediaCount,
  scrubToken,
  withToken,
} from "./hostLogic";
import { fetchAsFile } from "./streamImport";

/** The FilmCraft build is served from the API origin at `/editor/`. */
export const EDITOR_IFRAME_SRC = "/editor/?host=parent";

const READY_TIMEOUT_MS = 2 * 60 * 1000;
const DOWNLOAD_REVOKE_MS = 60_000;

const OPENING_TEXT = "Opening the editor…";
const OPENING_PROJECT_TEXT = "Opening the project…";
const EDITING_CLEAN_TEXT = "Editing. Saving creates a new Dossier revision.";
const EDITING_DIRTY_TEXT = "Editing. Unsaved changes in the editor.";
const FAILED_TEXT = "Could not open the editor.";

export type EditorSessionState =
  | "opening"
  | "waiting"
  | "importing"
  | "opening-project"
  | "editing"
  | "saved"
  | "stale"
  | "expired"
  | "failed";

/** What a desktop bundle download will transfer, stated before it starts. */
export interface DesktopBundle {
  /** The archive's exact payload size: the project plus every bundled file. */
  sizeBytes: number;
  /** How many files the archive carries beside the project. */
  files: number;
}

/** The resolved shape of one `filmcraft.importFiles` call. */
export interface FilmCraftImportResult {
  paths?: string[];
  errors?: string[];
}

/** The minimal FilmCraft surface the host drives on its iframe window. */
export interface FilmCraftEditorApi {
  importFiles(files: File[]): Promise<FilmCraftImportResult | void>;
  openProject(src: string | File): Promise<unknown>;
}

export interface UseEditorSessionResult {
  /** Current state-machine state. */
  state: EditorSessionState;
  /** Sentence-case status line for the current state; always token-scrubbed. */
  statusText: string;
  /** Non-fatal warnings in order (skipped files, conflicts, missing media). */
  warnings: string[];
  /** Fatal or save error detail, token-scrubbed, or null when there is none. */
  error: string | null;
  /** True while the editor reports unsaved changes (`filmcraft:dirty`). */
  dirty: boolean;
  /** Missing-media count reported by `openProject`; 0 until the project opens. */
  missingMediaCount: number;
  /** Revision number after a successful project save (`Saved r<N>`), else null. */
  savedRevision: number | null;
  /** True in `saved`/`stale`/`expired`/`failed`, when Reopen should be offered. */
  canReopen: boolean;
  /** The desktop editing bundle's size, once the session states it. */
  bundle: DesktopBundle | null;
  /**
   * Start the desktop bundle download. The plan is re-checked first, so a
   * failed download is an in-page error rather than a corrupt file.
   */
  downloadBundle: () => Promise<void>;
  /** Start over: bump the generation, remount the iframe, open a fresh session. */
  reopen: () => void;
  /**
   * Generation counter; combined with the episode id as the iframe `key`
   * so reopen remounts it.
   */
  iframeKey: number;
  /** Attach to the editor iframe element; the hook reads its `contentWindow`. */
  iframeRef: RefObject<HTMLIFrameElement | null>;
  /** The iframe `src` (`/editor/?host=parent`). */
  iframeSrc: string;
}

interface Snapshot {
  state: EditorSessionState;
  statusText: string;
  warnings: string[];
  error: string | null;
  dirty: boolean;
  missingMediaCount: number;
  savedRevision: number | null;
  bundle: DesktopBundle | null;
}

function freshSnapshot(): Snapshot {
  return {
    state: "opening",
    statusText: OPENING_TEXT,
    warnings: [],
    error: null,
    dirty: false,
    missingMediaCount: 0,
    savedRevision: null,
    bundle: null,
  };
}

/**
 * Per-generation control record. One record is created per (episode,
 * generation) pair and stored in a ref, so a React StrictMode remount reuses
 * the in-flight flow instead of POSTing a second edit session. Async
 * continuations check `isCurrent` before touching state: a retired record
 * (reopen, episode change, unmount) makes late resolutions no-ops.
 */
interface SessionControl {
  key: string;
  cancelled: boolean;
  capabilityToken: string | null;
  baseRevision: number;
  projectUrl: string | null;
  bundleUrl: string | null;
  stale: boolean;
  expired: boolean;
  saving: boolean;
  saveChain: Promise<void>;
  iframeReady: boolean;
  readySettle: { resolve: () => void; reject: (error: Error) => void } | null;
  readyTimer: ReturnType<typeof setTimeout> | null;
  cancelTimer: ReturnType<typeof setTimeout> | null;
  streamAbort: AbortController | null;
}

interface SavePayload {
  name: string;
  bytes: ArrayBuffer | ArrayBufferView<ArrayBuffer>;
  projectUrl: string | null;
  token: string | null;
  baseRevision: number;
  control: SessionControl;
}

class FlowCancelledError extends Error {
  constructor() {
    super("Editor session cancelled.");
    this.name = "FlowCancelledError";
  }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error ?? "Unknown error");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/** The server's one-line detail for a failed save PUT, token-scrubbed. */
async function readSaveErrorDetail(response: Response): Promise<string> {
  let detail = "";
  try {
    const body = (await response.json()) as unknown;
    if (isRecord(body)) {
      if (typeof body.detail === "string") detail = body.detail;
      else if (typeof body.code === "string") detail = body.code;
    }
  } catch {
    // Not the JSON envelope; the status line is all we have.
  }
  return scrubToken(detail || `${response.status} ${response.statusText}`);
}

/**
 * Own the FilmCraft editor session for one episode: create the edit session,
 * wait for the iframe, import every virtual file, open the project, and write
 * project saves back as new Dossier revisions. Render
 * `<iframe key={generationKey} ref={iframeRef} src={iframeSrc} />` (episode
 * id + `iframeKey`) alongside it, so an episode change remounts a fresh
 * editor instead of reusing the previous episode's loaded one.
 */
export function useEditorSession(episodeId: string | null | undefined): UseEditorSessionResult {
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const controlRef = useRef<SessionControl | null>(null);
  const mountedRef = useRef(false);
  const dirtyRef = useRef(false);
  const [iframeKey, setIframeKey] = useState(0);
  const [snapshot, setSnapshot] = useState<Snapshot>(freshSnapshot);

  const reopen = useCallback(() => {
    setIframeKey((key) => key + 1);
  }, []);

  const isCurrent = (control: SessionControl): boolean =>
    mountedRef.current && !control.cancelled && controlRef.current === control;

  const update = (control: SessionControl, patch: Partial<Snapshot>): void => {
    if (!isCurrent(control)) return;
    setSnapshot((prev) => ({ ...prev, ...patch }));
  };

  const updateWith = (
    control: SessionControl,
    updater: (prev: Snapshot) => Partial<Snapshot>,
  ): void => {
    if (!isCurrent(control)) return;
    setSnapshot((prev) => ({ ...prev, ...updater(prev) }));
  };

  const appendWarnings = (control: SessionControl, texts: string[]): void => {
    if (texts.length === 0) return;
    updateWith(control, (prev) => ({ warnings: [...prev.warnings, ...texts] }));
  };

  const clearReady = (control: SessionControl): void => {
    if (control.readyTimer) clearTimeout(control.readyTimer);
    control.readyTimer = null;
    control.readySettle = null;
  };

  /** Permanently stop a generation: abort its fetch and fail its waits. */
  const retire = (control: SessionControl): void => {
    control.cancelled = true;
    control.streamAbort?.abort();
    control.streamAbort = null;
    if (control.cancelTimer) clearTimeout(control.cancelTimer);
    control.cancelTimer = null;
    const settle = control.readySettle;
    clearReady(control);
    settle?.reject(new FlowCancelledError());
  };

  const waitForReady = (control: SessionControl): Promise<void> => {
    if (control.iframeReady) return Promise.resolve();
    return new Promise((resolve, reject) => {
      control.readySettle = { resolve, reject };
      control.readyTimer = setTimeout(() => {
        const settle = control.readySettle;
        clearReady(control);
        settle?.reject(new Error("The editor did not become ready in time."));
      }, READY_TIMEOUT_MS);
    });
  };

  const editorApi = (): FilmCraftEditorApi => {
    const frameWindow = iframeRef.current?.contentWindow as
      | (Window & { filmcraft?: unknown })
      | null
      | undefined;
    const candidate = frameWindow?.filmcraft as Partial<FilmCraftEditorApi> | undefined;
    if (
      !candidate ||
      typeof candidate.importFiles !== "function" ||
      typeof candidate.openProject !== "function"
    ) {
      throw new Error("The editor could not be opened.");
    }
    return candidate as FilmCraftEditorApi;
  };

  /**
   * Stream one session file into an iframe-realm `File`. The abort
   * controller is parked on the control record so `retire()` (reopen,
   * episode change, unmount) cancels the fetch/reader mid-transfer; the
   * `finally` clears it only if it is still the current controller.
   */
  const fetchStreamedFile = async (
    control: SessionControl,
    url: string,
    name: string,
    onProgress?: (receivedBytes: number, totalBytes: number | null) => void,
  ): Promise<File> => {
    const frameWindow = iframeRef.current?.contentWindow;
    if (!frameWindow) {
      throw new Error("The editor could not be opened.");
    }
    const controller = new AbortController();
    control.streamAbort = controller;
    try {
      return await fetchAsFile(url, name, frameWindow, {
        signal: controller.signal,
        onProgress,
      });
    } finally {
      if (control.streamAbort === controller) control.streamAbort = null;
    }
  };

  /**
   * POST the session. There is no encode to wait for: the API mints a session
   * whose media names are the episode's masters, so a failure here is final
   * (an unknown episode, no stored project, or a master that is gone).
   */
  const createSession = async (control: SessionControl, id: string): Promise<EditSession> => {
    const session = await api.createEditSession(id);
    if (!isCurrent(control)) throw new FlowCancelledError();
    return session;
  };

  const importVirtualFiles = async (
    control: SessionControl,
    session: EditSession,
  ): Promise<void> => {
    const editor = editorApi();
    const { imports, conflicts, invalid } = collectImports(session);
    const warnings: string[] = [];
    if (invalid > 0) {
      warnings.push(invalid === 1 ? "1 file was skipped." : `${invalid} files were skipped.`);
    }
    if (conflicts.length > 0) {
      warnings.push("Duplicate file names were skipped. The first file was kept.");
    }
    appendWarnings(control, warnings);
    for (let index = 0; index < imports.length; index += 1) {
      if (!isCurrent(control)) return;
      const item = imports[index];
      const friendlyName = friendlyEditorFileName(item.name);
      // The session states each file's exact size; say what this download
      // costs before it starts ("Loading file 2 of 3: cam0.mov (11.0 GB)…").
      const sizeHint = item.sizeBytes === null ? "" : ` (${formatBytes(item.sizeBytes)})`;
      const baseStatus = `Loading file ${index + 1} of ${imports.length}: ${friendlyName}${sizeHint}…`;
      update(control, {
        state: "importing",
        statusText: scrubToken(baseStatus),
        error: null,
      });
      let lastProgressStatus = baseStatus;
      const onProgress = (receivedBytes: number, totalBytes: number | null): void => {
        if (totalBytes === null) return;
        const receivedMb = (receivedBytes / (1024 * 1024)).toFixed(1);
        const totalMb = (totalBytes / (1024 * 1024)).toFixed(1);
        const statusText = `${baseStatus} ${receivedMb} / ${totalMb} MB`;
        if (statusText === lastProgressStatus) return;
        lastProgressStatus = statusText;
        update(control, { state: "importing", statusText: scrubToken(statusText) });
      };
      const attemptImport = async (): Promise<FilmCraftImportResult | void> => {
        const file = await fetchStreamedFile(
          control,
          withToken(item.url, control.capabilityToken ?? ""),
          item.name,
          onProgress,
        );
        if (!isCurrent(control)) throw new FlowCancelledError();
        return editor.importFiles([file]);
      };
      let result: FilmCraftImportResult | void;
      try {
        result = await attemptImport();
      } catch (firstError) {
        if (!isCurrent(control)) throw new FlowCancelledError();
        // Multi-hundred-megabyte imports can abort transiently in the
        // renderer (a fetch that dies mid-transfer); one retry of the
        // whole fetch+import attempt absorbs those without hiding a
        // deterministic failure.
        try {
          result = await attemptImport();
        } catch {
          throw new Error(`Importing ${friendlyName} failed: ${scrubToken(messageOf(firstError))}`);
        }
      }
      if (result && Array.isArray(result.errors) && result.errors.length > 0) {
        throw new Error(
          `Importing ${friendlyName} failed: ${scrubToken(result.errors.join("; "))}`,
        );
      }
      const expected = `/files/${item.name}`;
      if (result && Array.isArray(result.paths) && !result.paths.includes(expected)) {
        throw new Error(
          `Importing ${friendlyName} failed: the editor registered ${scrubToken(
            result.paths.join(", ") || "nothing",
          )} instead of ${expected}.`,
        );
      }
    }
  };

  const openBrowserProject = async (
    control: SessionControl,
    session: EditSession,
  ): Promise<void> => {
    const editor = editorApi();
    update(control, { state: "opening-project", statusText: OPENING_PROJECT_TEXT });
    const projectUrl = withToken(session.project.url, control.capabilityToken ?? "");
    const projectName =
      projectUrl.split("?")[0].split("#")[0].split("/").filter(Boolean).pop() ?? "project";
    const projectFile = await fetchStreamedFile(control, projectUrl, projectName);
    if (!isCurrent(control)) return;
    const result = await editor.openProject(projectFile);
    if (!isCurrent(control)) return;
    const missing = missingMediaCount(result);
    if (missing > 0) {
      updateWith(control, (prev) => ({
        warnings: [
          ...prev.warnings,
          `The project opened with ${missing} missing media file${missing === 1 ? "" : "s"}; the session may not cover every clip in it.`,
        ],
        missingMediaCount: missing,
      }));
    }
  };

  /**
   * Learn the desktop bundle's size for the live session. The download is a
   * convenience: a failed lookup leaves the action hidden instead of failing
   * the editor, and a response without the expected fields is ignored.
   */
  const loadBundle = async (control: SessionControl, id: string, token: string): Promise<void> => {
    let info: EditBundle;
    try {
      info = await api.getEditBundle(id, token);
    } catch {
      return;
    }
    if (!isCurrent(control)) return;
    if (
      typeof info?.url !== "string" ||
      typeof info.size_bytes !== "number" ||
      typeof info.files !== "number"
    ) {
      return;
    }
    control.bundleUrl = info.url;
    update(control, {
      bundle: { sizeBytes: info.size_bytes, files: info.files },
    });
  };

  /**
   * Start the bundle download through a transient anchor. The plan is fetched
   * again first: a moved head (409) or an expired session (401) must surface
   * as the API's message in the rail, never as an error envelope saved under
   * the download's name. A navigation cannot send a header, so the capability
   * rides that request's query - the same shape the host's media fetches use,
   * and the API's access log redacts it. The anchor never stays in the
   * document.
   */
  const downloadBundle = useCallback(async (): Promise<void> => {
    const control = controlRef.current;
    if (!control || control.cancelled || !control.bundleUrl || !control.capabilityToken) {
      return;
    }
    const token = control.capabilityToken;
    let url = control.bundleUrl;
    try {
      const plan = await api.getEditBundle(episodeId ?? "", token);
      if (!isCurrent(control)) return;
      if (typeof plan?.url === "string") url = plan.url;
    } catch (error) {
      if (!isCurrent(control)) return;
      update(control, {
        statusText: "Download failed.",
        error: scrubToken(messageOf(error)),
      });
      return;
    }
    const anchor = document.createElement("a");
    anchor.href = withToken(url, token);
    anchor.download = "";
    anchor.rel = "noopener";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
  }, [episodeId]);

  const runFlow = async (control: SessionControl): Promise<void> => {
    dirtyRef.current = false;
    update(control, freshSnapshot());
    if (!episodeId || !isEpisodeUuid(episodeId)) {
      update(control, {
        state: "failed",
        statusText: FAILED_TEXT,
        error:
          "This link does not point to a valid episode. Open the editor from an episode in Dossier.",
      });
      return;
    }
    try {
      const session = await createSession(control, episodeId);
      if (!isCurrent(control)) return;
      control.capabilityToken = session.token;
      control.baseRevision = session.base_revision;
      control.projectUrl = session.project.url;
      control.stale = false;
      control.expired = false;
      void loadBundle(control, episodeId, session.token);

      // Masters are the only media: say what that costs before downloading.
      const notice = mastersNotice(session);
      if (notice) appendWarnings(control, [notice]);
      update(control, { state: "waiting", statusText: OPENING_TEXT });
      await waitForReady(control);
      if (!isCurrent(control)) return;

      await importVirtualFiles(control, session);
      if (!isCurrent(control)) return;

      await openBrowserProject(control, session);
      if (!isCurrent(control)) return;

      update(control, {
        state: "editing",
        statusText: dirtyRef.current ? EDITING_DIRTY_TEXT : EDITING_CLEAN_TEXT,
        error: null,
      });
    } catch (error) {
      if (error instanceof FlowCancelledError || !isCurrent(control)) return;
      update(control, {
        state: "failed",
        statusText: FAILED_TEXT,
        error: scrubToken(messageOf(error)),
      });
    }
  };

  const downloadSave = (control: SessionControl, payload: SavePayload): void => {
    const blob = new Blob([payload.bytes], { type: "application/octet-stream" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = payload.name || "filmcraft-download";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), DOWNLOAD_REVOKE_MS);
    update(control, {
      statusText: scrubToken(`Downloaded ${payload.name || "export"}.`),
    });
  };

  const handleSave = async (payload: SavePayload): Promise<void> => {
    const { control } = payload;
    // A save queued behind an earlier one must not write (or download) once
    // its generation has been reopened away.
    if (!isCurrent(control)) return;
    if (!isProjectSave(payload.name, payload.bytes)) {
      downloadSave(control, payload);
      return;
    }
    if (!payload.projectUrl || !payload.token || !payload.baseRevision) {
      update(control, {
        error: "The editor is not attached to a Dossier session. Nothing was written.",
      });
      return;
    }
    if (control.expired) {
      update(control, {
        statusText: "This editor session has expired.",
        error: "Nothing was written. Reopen to try again.",
      });
      return;
    }
    if (control.stale) {
      update(control, {
        error: "This session can no longer save. Reopen before saving. Nothing was written.",
      });
      return;
    }

    control.saving = true;
    update(control, {
      statusText: scrubToken(`Saving ${payload.name} as a new revision…`),
      error: null,
    });
    let response: Response;
    try {
      response = await fetch(payload.projectUrl, {
        method: "PUT",
        headers: {
          "Content-Type": "application/octet-stream",
          "If-Match": `"rev-${payload.baseRevision}"`,
          "X-Dossier-Edit-Token": payload.token,
        },
        body: payload.bytes as BodyInit,
      });
    } catch (error) {
      control.saving = false;
      update(control, {
        statusText: "Save failed.",
        error: scrubToken(messageOf(error)),
      });
      return;
    }
    control.saving = false;
    if (!isCurrent(control)) return;

    if (response.ok) {
      const saved = (await response.json().catch(() => null)) as unknown;
      const revision =
        isRecord(saved) && typeof saved.revision === "number" ? saved.revision : null;
      // The session's base is now behind the head by design; the editor is
      // offered Reopen instead of a second import into the running editor.
      control.stale = true;
      update(control, {
        state: "saved",
        savedRevision: revision,
        statusText:
          revision === null
            ? "Saved the new head. Reopen to load the newest revision."
            : `Saved r${revision}. Reopen to load the newest revision.`,
        error: null,
      });
      return;
    }
    if (response.status === 409) {
      control.stale = true;
      update(control, {
        state: "stale",
        statusText: "Save rejected.",
        error: "Saved elsewhere. Nothing was written. Reopen to load the newest revision.",
      });
      return;
    }
    if (response.status === 401) {
      control.stale = true;
      control.expired = true;
      update(control, {
        state: "expired",
        statusText: "This editor session has expired.",
        error: "Nothing was written. Reopen to try again.",
      });
      return;
    }
    const detail = await readSaveErrorDetail(response);
    if (!isCurrent(control)) return;
    if (response.status === 413) {
      update(control, {
        statusText: "Save failed.",
        error: `The project is too large to save. ${detail}`,
      });
      return;
    }
    if (response.status === 422) {
      update(control, {
        statusText: "Save failed.",
        error: `The project was rejected. ${detail}`,
      });
      return;
    }
    update(control, {
      statusText: "Save failed.",
      error: detail,
    });
  };

  const enqueueSave = (control: SessionControl, data: Record<string, unknown>): void => {
    const { bytes } = data;
    if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes))) {
      update(control, {
        statusText: "Save failed.",
        error: "The editor sent an empty save. Nothing was written.",
      });
      return;
    }
    // Capture the session pieces now: a queued save must never be written
    // under a newer generation's base revision or token.
    const payload: SavePayload = {
      name: typeof data.name === "string" ? data.name : "",
      bytes: bytes as ArrayBuffer | ArrayBufferView<ArrayBuffer>,
      baseRevision: control.baseRevision,
      token: control.capabilityToken,
      projectUrl: control.projectUrl,
      control,
    };
    control.saveChain = control.saveChain
      .then(() => handleSave(payload))
      .catch((error) => {
        if (error instanceof FlowCancelledError) return;
        update(control, {
          state: "failed",
          statusText: "Could not save the project.",
          error: scrubToken(messageOf(error)),
        });
      });
  };

  useEffect(() => {
    mountedRef.current = true;
    const key = JSON.stringify([episodeId ?? "", iframeKey]);
    let control = controlRef.current;
    if (!control || control.key !== key || control.cancelled) {
      if (control) retire(control);
      control = {
        key,
        cancelled: false,
        capabilityToken: null,
        baseRevision: 0,
        projectUrl: null,
        stale: false,
        expired: false,
        saving: false,
        saveChain: Promise.resolve(),
        bundleUrl: null,
        iframeReady: false,
        readySettle: null,
        readyTimer: null,
        cancelTimer: null,
        streamAbort: null,
      };
      controlRef.current = control;
      void runFlow(control);
    } else if (control.cancelTimer) {
      // StrictMode remount: reuse the in-flight flow (and its single POST)
      // instead of starting a second session for the same mount.
      clearTimeout(control.cancelTimer);
      control.cancelTimer = null;
    }
    const active = control;

    const onMessage = (event: MessageEvent): void => {
      // Only the iframe this hook rendered, on this page's origin, is heard.
      if (event.origin !== window.location.origin) return;
      const frameWindow = iframeRef.current?.contentWindow;
      if (!frameWindow || event.source !== frameWindow) return;
      const current = controlRef.current;
      if (!current || current.cancelled) return;
      const data = event.data as unknown;
      if (!isRecord(data) || typeof data.type !== "string") return;

      switch (data.type) {
        case "filmcraft:ready": {
          current.iframeReady = true;
          const settle = current.readySettle;
          clearReady(current);
          settle?.resolve();
          break;
        }
        case "filmcraft:save":
          enqueueSave(current, data);
          break;
        case "filmcraft:dirty": {
          const dirty = Boolean(data.dirty);
          dirtyRef.current = dirty;
          updateWith(current, (prev) => ({
            dirty,
            ...(prev.state === "editing" && !current.saving
              ? { statusText: dirty ? EDITING_DIRTY_TEXT : EDITING_CLEAN_TEXT }
              : {}),
          }));
          break;
        }
        case "filmcraft:failed": {
          const reason =
            typeof data.error === "string" && data.error
              ? data.error
              : data.error == null
                ? "unknown error"
                : String(data.error);
          update(current, {
            state: "failed",
            statusText: "The editor failed.",
            error: scrubToken(reason),
          });
          break;
        }
        default:
          break;
      }
    };

    const onBeforeUnload = (event: BeforeUnloadEvent): void => {
      if (!dirtyRef.current) return;
      event.preventDefault();
      event.returnValue = "";
    };

    window.addEventListener("message", onMessage);
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => {
      window.removeEventListener("message", onMessage);
      window.removeEventListener("beforeunload", onBeforeUnload);
      mountedRef.current = false;
      // Defer retiring by a tick: a StrictMode remount re-runs this effect
      // synchronously and clears the timer, reusing the same control record.
      // A real unmount lets it fire, aborting the transfer and failing waits.
      if (controlRef.current === active && !active.cancelled) {
        if (active.cancelTimer) clearTimeout(active.cancelTimer);
        active.cancelTimer = setTimeout(() => {
          active.cancelTimer = null;
          retire(active);
        }, 0);
      }
    };
    // runFlow/enqueueSave close over refs and stable setters only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [episodeId, iframeKey]);

  const { state } = snapshot;
  return {
    state,
    statusText: snapshot.statusText,
    warnings: snapshot.warnings,
    error: snapshot.error,
    dirty: snapshot.dirty,
    missingMediaCount: snapshot.missingMediaCount,
    savedRevision: snapshot.savedRevision,
    canReopen: state === "saved" || state === "stale" || state === "expired" || state === "failed",
    bundle: snapshot.bundle,
    downloadBundle,
    reopen,
    iframeKey,
    iframeRef,
    iframeSrc: EDITOR_IFRAME_SRC,
  };
}
