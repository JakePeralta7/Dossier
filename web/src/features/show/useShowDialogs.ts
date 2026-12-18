import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ChangeEvent, type RefObject, useEffect, useReducer, useRef } from "react";
import { api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type { OperatorSettings, Season } from "../../api/types";

/** The operator caps the upload dialog reads; the rest of the settings shape is unused here. */
export type UploadCap = Pick<OperatorSettings, "upload_max_bytes" | "upload_max_files">;

export interface UploadDialogState {
  open: boolean;
  title: string;
  season: string;
  newSeasonName: string;
  files: File[];
  saving: boolean;
  progress: number | null;
  error: string | null;
  duplicate: { id: string; title: string } | null;
}

export interface NewSeasonDialogState {
  open: boolean;
  name: string;
  error: string | null;
  creating: boolean;
}

export interface RenameSeasonDialogState {
  season: Season | null;
  name: string;
  error: string | null;
  renaming: boolean;
}

export interface DeleteSeasonDialogState {
  season: Season | null;
  deleting: boolean;
  error: string | null;
}

export interface ShowDialogsState {
  upload: UploadDialogState;
  newSeason: NewSeasonDialogState;
  rename: RenameSeasonDialogState;
  delete: DeleteSeasonDialogState;
}

export const initialShowDialogsState: ShowDialogsState = {
  upload: {
    open: false,
    title: "",
    season: "",
    newSeasonName: "",
    files: [],
    saving: false,
    progress: null,
    error: null,
    duplicate: null,
  },
  newSeason: { open: false, name: "", error: null, creating: false },
  rename: { season: null, name: "", error: null, renaming: false },
  delete: { season: null, deleting: false, error: null },
};

export type ShowDialogsAction =
  | { type: "upload/open" }
  | { type: "upload/close" }
  | { type: "upload/title"; value: string }
  | { type: "upload/season"; value: string }
  | { type: "upload/newSeasonName"; value: string }
  | { type: "upload/filesSelected"; files: File[] }
  | { type: "upload/filesRejected"; message: string }
  | { type: "upload/error"; message: string | null }
  | { type: "upload/start" }
  | { type: "upload/progress"; progress: number }
  | { type: "upload/finish" }
  | { type: "upload/seasonCreated"; season: Season }
  | { type: "upload/duplicate"; notice: { id: string; title: string } }
  | { type: "newSeason/open" }
  | { type: "newSeason/close" }
  | { type: "newSeason/name"; value: string }
  | { type: "newSeason/error"; message: string | null }
  | { type: "newSeason/start" }
  | { type: "newSeason/finish" }
  | { type: "newSeason/created" }
  | { type: "rename/open"; season: Season }
  | { type: "rename/close" }
  | { type: "rename/name"; value: string }
  | { type: "rename/error"; message: string | null }
  | { type: "rename/start" }
  | { type: "rename/finish" }
  | { type: "rename/done" }
  | { type: "delete/open"; season: Season }
  | { type: "delete/close" }
  | { type: "delete/error"; message: string | null }
  | { type: "delete/start" }
  | { type: "delete/finish" }
  | { type: "delete/done" };

/**
 * Pure owner of the ShowPage dialog state machines. It mirrors the page's
 * previous `useState` semantics exactly: opening a dialog never resets its
 * draft, closing resets it, and a close request while a request is in flight
 * is ignored (the submit `finally` clears the flag).
 */
export function showDialogsReducer(
  state: ShowDialogsState,
  action: ShowDialogsAction,
): ShowDialogsState {
  switch (action.type) {
    case "upload/open":
      return { ...state, upload: { ...state.upload, open: true } };
    case "upload/close":
      return {
        ...state,
        upload: {
          ...state.upload,
          open: false,
          title: "",
          season: "",
          newSeasonName: "",
          files: [],
          error: null,
          duplicate: null,
        },
      };
    case "upload/title":
      return { ...state, upload: { ...state.upload, title: action.value } };
    case "upload/season":
      return { ...state, upload: { ...state.upload, season: action.value } };
    case "upload/newSeasonName":
      return { ...state, upload: { ...state.upload, newSeasonName: action.value } };
    case "upload/filesSelected":
      return {
        ...state,
        upload: { ...state.upload, files: action.files, error: null },
      };
    case "upload/filesRejected":
      return {
        ...state,
        upload: { ...state.upload, files: [], error: action.message },
      };
    case "upload/error":
      return { ...state, upload: { ...state.upload, error: action.message } };
    case "upload/start":
      return { ...state, upload: { ...state.upload, saving: true, error: null } };
    case "upload/progress":
      return { ...state, upload: { ...state.upload, progress: action.progress } };
    case "upload/finish":
      return { ...state, upload: { ...state.upload, saving: false, progress: null } };
    case "upload/seasonCreated":
      return {
        ...state,
        upload: {
          ...state.upload,
          season: action.season.id,
          newSeasonName: "",
        },
      };
    case "upload/duplicate":
      return { ...state, upload: { ...state.upload, duplicate: action.notice } };
    case "newSeason/open":
      return { ...state, newSeason: { open: true, name: "", error: null, creating: false } };
    case "newSeason/close":
      if (state.newSeason.creating) return state;
      return { ...state, newSeason: { open: false, name: "", error: null, creating: false } };
    case "newSeason/name":
      return { ...state, newSeason: { ...state.newSeason, name: action.value } };
    case "newSeason/error":
      return { ...state, newSeason: { ...state.newSeason, error: action.message } };
    case "newSeason/start":
      return { ...state, newSeason: { ...state.newSeason, creating: true, error: null } };
    case "newSeason/finish":
      return { ...state, newSeason: { ...state.newSeason, creating: false } };
    case "newSeason/created":
      return { ...state, newSeason: { ...state.newSeason, open: false, name: "" } };
    case "rename/open":
      return {
        ...state,
        rename: { season: action.season, name: action.season.name, error: null, renaming: false },
      };
    case "rename/close":
      if (state.rename.renaming) return state;
      return { ...state, rename: { season: null, name: "", error: null, renaming: false } };
    case "rename/name":
      return { ...state, rename: { ...state.rename, name: action.value } };
    case "rename/error":
      return { ...state, rename: { ...state.rename, error: action.message } };
    case "rename/start":
      return { ...state, rename: { ...state.rename, renaming: true, error: null } };
    case "rename/finish":
      return { ...state, rename: { ...state.rename, renaming: false } };
    case "rename/done":
      return { ...state, rename: { ...state.rename, season: null, name: "" } };
    case "delete/open":
      return { ...state, delete: { season: action.season, deleting: false, error: null } };
    case "delete/close":
      if (state.delete.deleting) return state;
      return { ...state, delete: { season: null, deleting: false, error: null } };
    case "delete/error":
      return { ...state, delete: { ...state.delete, error: action.message } };
    case "delete/start":
      return { ...state, delete: { ...state.delete, deleting: true, error: null } };
    case "delete/finish":
      return { ...state, delete: { ...state.delete, deleting: false } };
    case "delete/done":
      return { ...state, delete: { ...state.delete, season: null } };
    default:
      return state;
  }
}

export interface ShowDialogsOptions {
  showId: string;
  reload: () => Promise<void>;
  navigate: (to: string) => void;
}

export interface ShowDialogs {
  state: ShowDialogsState;
  uploadCap: UploadCap | null;
  fileInputRef: RefObject<HTMLInputElement | null>;
  folderInputRef: RefObject<HTMLInputElement | null>;
  openUpload(): void;
  closeUpload(next: boolean): void;
  setUploadTitle(value: string): void;
  setUploadSeason(value: string): void;
  setUploadNewSeasonName(value: string): void;
  chooseFiles(event: ChangeEvent<HTMLInputElement>): void;
  submitUpload(): Promise<void>;
  openNewSeason(): void;
  closeNewSeason(next: boolean): void;
  setNewSeasonName(value: string): void;
  submitNewSeason(): Promise<void>;
  openRenameSeason(season: Season): void;
  closeRenameSeason(next: boolean): void;
  setRenameName(value: string): void;
  submitRenameSeason(): Promise<void>;
  openDeleteSeason(season: Season): void;
  closeDeleteSeason(next: boolean): void;
  confirmDeleteSeason(): Promise<void>;
}

/**
 * Owns ShowPage's upload and season dialog effects: the operator-cap query,
 * the season mutations, the abortable upload protocol and the open/close and
 * submit handlers. The page keeps only composition and JSX.
 */
export function useShowDialogs({ showId, reload, navigate }: ShowDialogsOptions): ShowDialogs {
  const queryClient = useQueryClient();
  const [state, dispatch] = useReducer(showDialogsReducer, initialShowDialogsState);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);

  const uploadCapQuery = useQuery({
    queryKey: QUERY_KEYS.setup.operator(),
    queryFn: ({ signal }) => api.operatorSettings(signal),
    enabled: state.upload.open,
    retry: false,
  });
  const uploadCap = uploadCapQuery.data ?? null;

  const createSeasonMut = useMutation({
    mutationFn: (name: string) => api.createSeason(showId, name),
  });
  const renameSeasonMut = useMutation({
    mutationFn: (vars: { seasonId: string; name: string }) =>
      api.renameSeason(showId, vars.seasonId, vars.name),
  });
  const deleteSeasonMut = useMutation({
    mutationFn: (seasonId: string) => api.deleteSeason(showId, seasonId),
  });

  useEffect(() => {
    folderInputRef.current?.setAttribute("webkitdirectory", "");
    folderInputRef.current?.setAttribute("directory", "");
  }, []);

  const openUpload = () => dispatch({ type: "upload/open" });

  /**
   * Single user-facing close path for both the Dialog onOpenChange and the
   * footer Cancel: while saving it aborts the transfer and leaves the dialog
   * open; otherwise it resets the draft.
   */
  const closeUpload = (next: boolean) => {
    if (!next && state.upload.saving) {
      uploadAbortRef.current?.abort();
      return;
    }
    dispatch({ type: next ? "upload/open" : "upload/close" });
  };

  const setUploadTitle = (value: string) => dispatch({ type: "upload/title", value });
  const setUploadSeason = (value: string) => dispatch({ type: "upload/season", value });
  const setUploadNewSeasonName = (value: string) =>
    dispatch({ type: "upload/newSeasonName", value });

  // The operator cap is what ingest enforces after parsing; Starlette's
  // multipart parser additionally refuses more than 1000 parts before any
  // app code runs, with an opaque 400. Enforce the tighter of the two here so
  // the dialog explains the limit instead of surfacing a parser error.
  const chooseFiles = (event: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(event.target.files ?? []);
    const limit = Math.min(uploadCap?.upload_max_files ?? 1000, 1000);
    if (picked.length > limit) {
      dispatch({
        type: "upload/filesRejected",
        message: `That selection has ${picked.length} files; one upload accepts at most ${limit}.`,
      });
      event.target.value = "";
      return;
    }
    if (picked.length > 0) dispatch({ type: "upload/filesSelected", files: picked });
    event.target.value = "";
  };

  const submitUpload = async () => {
    const upload = state.upload;
    if (!upload.season) {
      dispatch({ type: "upload/error", message: "Choose a season for this episode." });
      return;
    }
    if (upload.season === "__new__" && !upload.newSeasonName.trim()) {
      dispatch({ type: "upload/error", message: "Enter a name for the new season." });
      return;
    }
    if (upload.files.length === 0) {
      dispatch({ type: "upload/error", message: "Choose files or a folder to upload." });
      return;
    }
    const limit = Math.min(uploadCap?.upload_max_files ?? 1000, 1000);
    if (upload.files.length > limit) {
      dispatch({
        type: "upload/error",
        message: `That selection has ${upload.files.length} files; one upload accepts at most ${limit}.`,
      });
      return;
    }
    dispatch({ type: "upload/start" });
    try {
      let seasonId = upload.season;
      if (upload.season === "__new__") {
        const created = await createSeasonMut.mutateAsync(upload.newSeasonName.trim());
        seasonId = created.id;
        // Keep the created season selected so a retry after an upload
        // failure uploads directly instead of re-creating it (409 trap).
        queryClient.setQueryData<Season[]>(QUERY_KEYS.shows.seasons(showId), (current) =>
          current ? [...current, created] : current,
        );
        dispatch({ type: "upload/seasonCreated", season: created });
      }
      const controller = new AbortController();
      uploadAbortRef.current = controller;
      dispatch({ type: "upload/progress", progress: 0 });
      const episode = await api.uploadEpisode(showId, {
        title: upload.title.trim(),
        seasonId,
        files: upload.files,
        paths: upload.files.map((file) => file.webkitRelativePath || file.name),
        onProgress: (percent) => dispatch({ type: "upload/progress", progress: percent }),
        signal: controller.signal,
      });
      dispatch({ type: "upload/close" });
      if (episode.already_existed) {
        // Nothing was imported and no analysis was restarted; stay here and
        // say so instead of silently opening the matched episode.
        dispatch({
          type: "upload/duplicate",
          notice: { id: episode.id, title: episode.title || "Untitled episode" },
        });
        await reload();
        return;
      }
      await reload();
      navigate(`/episodes/${episode.id}`);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        dispatch({ type: "upload/error", message: "Upload cancelled." });
      } else {
        dispatch({
          type: "upload/error",
          message: err instanceof Error ? err.message : "Ingest failed.",
        });
      }
    } finally {
      dispatch({ type: "upload/finish" });
      uploadAbortRef.current = null;
    }
  };

  const openNewSeason = () => dispatch({ type: "newSeason/open" });
  const closeNewSeason = (next: boolean) => {
    if (!next) dispatch({ type: "newSeason/close" });
  };
  const setNewSeasonName = (value: string) => dispatch({ type: "newSeason/name", value });

  const submitNewSeason = async () => {
    const name = state.newSeason.name.trim();
    if (!name) {
      dispatch({ type: "newSeason/error", message: "Enter a season name." });
      return;
    }
    dispatch({ type: "newSeason/start" });
    try {
      await createSeasonMut.mutateAsync(name);
      dispatch({ type: "newSeason/created" });
      await reload();
    } catch (err) {
      dispatch({
        type: "newSeason/error",
        message: err instanceof Error ? err.message : "Could not create the season.",
      });
    } finally {
      dispatch({ type: "newSeason/finish" });
    }
  };

  const openRenameSeason = (season: Season) => dispatch({ type: "rename/open", season });
  const closeRenameSeason = (next: boolean) => {
    if (!next) dispatch({ type: "rename/close" });
  };
  const setRenameName = (value: string) => dispatch({ type: "rename/name", value });

  const submitRenameSeason = async () => {
    const season = state.rename.season;
    if (!season) return;
    const name = state.rename.name.trim();
    if (!name) {
      dispatch({ type: "rename/error", message: "Enter a season name." });
      return;
    }
    dispatch({ type: "rename/start" });
    try {
      await renameSeasonMut.mutateAsync({ seasonId: season.id, name });
      dispatch({ type: "rename/done" });
      await reload();
    } catch (err) {
      dispatch({
        type: "rename/error",
        message: err instanceof Error ? err.message : "Could not rename the season.",
      });
    } finally {
      dispatch({ type: "rename/finish" });
    }
  };

  const openDeleteSeason = (season: Season) => dispatch({ type: "delete/open", season });
  const closeDeleteSeason = (next: boolean) => {
    if (!next) dispatch({ type: "delete/close" });
  };

  const confirmDeleteSeason = async () => {
    const season = state.delete.season;
    if (!season) return;
    dispatch({ type: "delete/start" });
    try {
      await deleteSeasonMut.mutateAsync(season.id);
      dispatch({ type: "delete/done" });
      await reload();
    } catch (err) {
      dispatch({
        type: "delete/error",
        message: err instanceof Error ? err.message : "Could not delete the season.",
      });
    } finally {
      dispatch({ type: "delete/finish" });
    }
  };

  return {
    state,
    uploadCap,
    fileInputRef,
    folderInputRef,
    openUpload,
    closeUpload,
    setUploadTitle,
    setUploadSeason,
    setUploadNewSeasonName,
    chooseFiles,
    submitUpload,
    openNewSeason,
    closeNewSeason,
    setNewSeasonName,
    submitNewSeason,
    openRenameSeason,
    closeRenameSeason,
    setRenameName,
    submitRenameSeason,
    openDeleteSeason,
    closeDeleteSeason,
    confirmDeleteSeason,
  };
}
