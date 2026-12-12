/** localStorage key for the queue's single-key shortcuts; `off` disables them. */
export const SHORTCUTS_STORAGE_KEY = "dossier.review.shortcuts";

/** Read the persisted shortcut preference; shortcuts default to on. */
export function readShortcutsEnabled(): boolean {
  try {
    return window.localStorage.getItem(SHORTCUTS_STORAGE_KEY) !== "off";
  } catch {
    return true;
  }
}

/** Persist the shortcut preference; a blocked storage keeps the session value. */
export function persistShortcuts(enabled: boolean): void {
  try {
    window.localStorage.setItem(SHORTCUTS_STORAGE_KEY, enabled ? "on" : "off");
  } catch {
    // Blocked storage must not break the toggle for this session.
  }
}
