import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useDelayedLoading } from "./useDelayedLoading";

describe("useDelayedLoading", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("stays hidden before the delay, shows after it, hides immediately on finish", () => {
    vi.useFakeTimers();
    const { result, rerender } = renderHook(({ loading }) => useDelayedLoading(loading), {
      initialProps: { loading: true },
    });

    expect(result.current).toBe(false);
    act(() => vi.advanceTimersByTime(199));
    expect(result.current).toBe(false);
    act(() => vi.advanceTimersByTime(1));
    expect(result.current).toBe(true);

    rerender({ loading: false });
    expect(result.current).toBe(false);
  });

  it("never shows for a load shorter than the delay", () => {
    vi.useFakeTimers();
    const { result, rerender } = renderHook(({ loading }) => useDelayedLoading(loading), {
      initialProps: { loading: false },
    });

    rerender({ loading: true });
    act(() => vi.advanceTimersByTime(100));
    rerender({ loading: false });
    act(() => vi.advanceTimersByTime(500));

    expect(result.current).toBe(false);
  });
});
