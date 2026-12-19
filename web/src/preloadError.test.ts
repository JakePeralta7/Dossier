import {
  handleVitePreloadError,
  installVitePreloadErrorHandler,
  PRELOAD_RELOAD_GUARD_WINDOW_MS,
} from "@jakeperalta7/ui-components/lib/preloadError";
import { afterEach, describe, expect, it, vi } from "vitest";

const STORAGE_KEY = "dossier:vite-preload-error-reload-at";

describe("dossier preload recovery", () => {
  afterEach(() => {
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("reloads once per guard window and again after it expires", () => {
    const reload = vi.fn();
    let now = 1_000;
    const options = { storageKey: STORAGE_KEY, now: () => now, reload };

    handleVitePreloadError(undefined, options);
    handleVitePreloadError(undefined, options);
    expect(reload).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem(STORAGE_KEY)).toBe("1000");

    now += PRELOAD_RELOAD_GUARD_WINDOW_MS + 1;
    handleVitePreloadError(undefined, options);
    expect(reload).toHaveBeenCalledTimes(2);
  });

  it("registers once per storage key and frees the key on uninstall", () => {
    const add = vi.spyOn(window, "addEventListener");
    const remove = vi.spyOn(window, "removeEventListener");
    const uninstall = installVitePreloadErrorHandler({ storageKey: STORAGE_KEY, reload: vi.fn() });
    const second = installVitePreloadErrorHandler({ storageKey: STORAGE_KEY, reload: vi.fn() });

    expect(add.mock.calls.filter(([type]) => type === "vite:preloadError")).toHaveLength(1);
    second();
    uninstall();
    expect(remove.mock.calls.filter(([type]) => type === "vite:preloadError")).toHaveLength(1);

    const third = installVitePreloadErrorHandler({ storageKey: STORAGE_KEY, reload: vi.fn() });
    third();
  });
});
