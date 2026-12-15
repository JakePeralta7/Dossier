import { afterEach, describe, expect, it, vi } from "vitest";
import { handleVitePreloadError } from "./preloadError";

describe("handleVitePreloadError", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.sessionStorage.clear();
  });

  it("reloads once on a preload error and suppresses an immediate repeat", () => {
    const reload = vi.fn();
    Object.defineProperty(window, "location", {
      value: { reload },
      configurable: true,
    });
    handleVitePreloadError();
    handleVitePreloadError();
    expect(reload).toHaveBeenCalledTimes(1);
  });
});
