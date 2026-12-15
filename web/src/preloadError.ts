/**
 * Stale-chunk recovery for the vite preloadError event (fleet parity with
 * Plogger/Dispatch). Vite dispatches this event when a dynamically
 * imported chunk (here: the lazy editor route) fails to preload,
 * classically because a deploy replaced the hashed assets the already
 * loaded page references. Reloading fetches the current index.html and
 * chunk hashes.
 *
 * Anti-loop guard: a preload error within RELOAD_GUARD_WINDOW_MS of the
 * reload-triggering error does not reload again, so a persistently
 * failing chunk cannot reload-loop the tab.
 */
const RELOAD_GUARD_KEY = "dossier:vite-preload-error-reload-at";
const RELOAD_GUARD_WINDOW_MS = 10_000;

let installed = false;

function readLastReloadAt(): number {
  try {
    return Number(window.sessionStorage.getItem(RELOAD_GUARD_KEY)) || 0;
  } catch {
    return 0;
  }
}

function rememberReloadAt(now: number): void {
  try {
    window.sessionStorage.setItem(RELOAD_GUARD_KEY, String(now));
  } catch {
    // Storage unavailable: the guard is best-effort, reload still applies.
  }
}

export function handleVitePreloadError(event?: Event): void {
  const now = Date.now();
  const lastReloadAt = readLastReloadAt();
  if (lastReloadAt > 0 && now - lastReloadAt < RELOAD_GUARD_WINDOW_MS) {
    return;
  }
  rememberReloadAt(now);
  event?.preventDefault();
  window.location.reload();
}

/** Register the handler once, at app entry (see main.tsx). */
export function installVitePreloadErrorHandler(): void {
  if (installed) {
    return;
  }
  installed = true;
  window.addEventListener("vite:preloadError", handleVitePreloadError);
}
