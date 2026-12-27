import { act, renderHook, waitFor } from "@testing-library/react";
import { type ReactNode, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { SetupStatus } from "../api/types";
import { createTestQueryClient, TestQueryProvider } from "../test/query";
import { type UseModelDownloadOptions, useModelDownload } from "./useModelDownload";

function makeStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
  return {
    setup_complete: false,
    s3_configured: false,
    s3_endpoint_url: null,
    s3_bucket: null,
    s3_region: null,
    s3_addressing_style: null,
    access_key_present: false,
    secret_key_present: false,
    models_state: "not_started",
    models_total: 0,
    models_done: 0,
    models_current: null,
    models_error_code: null,
    ...overrides,
  };
}

type HarnessOptions = Omit<UseModelDownloadOptions<void>, "status" | "onStatus">;

function useHarness(initial: SetupStatus, options: HarnessOptions) {
  const [status, setStatus] = useState(initial);
  const hook = useModelDownload<void>({ status, onStatus: setStatus, ...options });
  return { status, ...hook };
}

function wrapperFor(client: ReturnType<typeof createTestQueryClient>) {
  return ({ children }: { children: ReactNode }) => (
    <TestQueryProvider client={client}>{children}</TestQueryProvider>
  );
}

async function flushMicrotasksAndTimers(): Promise<void> {
  for (let index = 0; index < 5; index += 1) {
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(1);
  }
}

async function flushAsync(): Promise<void> {
  await act(async () => {
    await flushMicrotasksAndTimers();
  });
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
    await flushMicrotasksAndTimers();
  });
}

afterEach(() => {
  vi.useRealTimers();
});

describe("useModelDownload", () => {
  it("polls at MODELS_POLL_MS while downloading and stops on a terminal status", async () => {
    vi.useFakeTimers();
    const queryFn = vi
      .fn<() => Promise<SetupStatus>>()
      .mockResolvedValueOnce(makeStatus({ models_state: "downloading", models_total: 2 }))
      .mockResolvedValueOnce(makeStatus({ models_state: "failed" }));
    const request = vi.fn<() => Promise<SetupStatus>>();

    const { result, unmount } = renderHook(
      () =>
        useHarness(makeStatus({ models_state: "downloading", models_total: 2 }), {
          queryKey: ["models-download-terminal"],
          queryFn,
          request,
          shouldStopPolling: (next) => next.models_state === "failed",
        }),
      { wrapper: wrapperFor(createTestQueryClient()) },
    );

    await flushAsync();
    expect(queryFn).toHaveBeenCalledTimes(1);

    await advance(2000);
    expect(queryFn).toHaveBeenCalledTimes(2);
    expect(result.current.status.models_state).toBe("failed");
    expect(result.current.polling).toBe(false);

    await advance(6000);
    expect(queryFn).toHaveBeenCalledTimes(2);
    unmount();
  });

  it("stops polling on unmount", async () => {
    vi.useFakeTimers();
    const queryFn = vi
      .fn<() => Promise<SetupStatus>>()
      .mockResolvedValue(makeStatus({ models_state: "downloading" }));

    const { unmount } = renderHook(
      () =>
        useHarness(makeStatus({ models_state: "downloading" }), {
          queryKey: ["models-download-unmount"],
          queryFn,
          request: vi.fn<() => Promise<SetupStatus>>(),
        }),
      { wrapper: wrapperFor(createTestQueryClient()) },
    );

    await flushAsync();
    expect(queryFn).toHaveBeenCalledTimes(1);
    await advance(2000);
    expect(queryFn).toHaveBeenCalledTimes(2);

    unmount();
    await advance(6000);
    expect(queryFn).toHaveBeenCalledTimes(2);
  });

  it("keeps polling through a not_started poll while a request is in flight", async () => {
    const queryFn = vi
      .fn<() => Promise<SetupStatus>>()
      .mockResolvedValue(makeStatus({ models_state: "not_started" }));
    const onPolled = vi.fn();
    let resolveRequest!: (status: SetupStatus) => void;
    const requestResult = new Promise<SetupStatus>((resolve) => {
      resolveRequest = resolve;
    });
    const request = vi.fn<() => Promise<SetupStatus>>(() => requestResult);

    const { result, unmount } = renderHook(
      () =>
        useHarness(makeStatus(), {
          queryKey: ["models-download-inflight"],
          queryFn,
          request,
          shouldStopPolling: (next, inFlight) =>
            next.models_state === "complete" || (next.models_state === "not_started" && !inFlight),
          shouldStopAfterResult: (next) => next.models_state === "complete",
          onPolled,
        }),
      { wrapper: wrapperFor(createTestQueryClient()) },
    );

    let pending!: Promise<void>;
    act(() => {
      pending = result.current.runRequest();
    });
    await waitFor(() => expect(onPolled).toHaveBeenCalled());
    expect(result.current.requesting).toBe(true);
    expect(result.current.polling).toBe(true);

    await act(async () => {
      resolveRequest(makeStatus({ models_state: "complete" }));
      await pending;
    });
    await waitFor(() => expect(result.current.requesting).toBe(false));
    expect(result.current.status.models_state).toBe("complete");
    expect(result.current.polling).toBe(false);
    unmount();
  });

  it("surfaces request errors unless the polled status already failed", async () => {
    const error = new Error("download request failed");
    const onRequestError = vi.fn();
    const failedQueryKey = ["models-download-error"];
    const { result: active, unmount: unmountActive } = renderHook(
      () =>
        useHarness(makeStatus(), {
          queryKey: failedQueryKey,
          queryFn: vi.fn<() => Promise<SetupStatus>>().mockResolvedValue(makeStatus()),
          request: vi.fn<() => Promise<SetupStatus>>().mockRejectedValue(error),
          onRequestError,
        }),
      { wrapper: wrapperFor(createTestQueryClient()) },
    );
    await act(async () => {
      await active.current.runRequest();
    });
    expect(onRequestError).toHaveBeenCalledWith(error);
    expect(active.current.requesting).toBe(false);
    unmountActive();

    const suppressedError = vi.fn();
    const { result: alreadyFailed, unmount: unmountFailed } = renderHook(
      () =>
        useHarness(makeStatus({ models_state: "failed" }), {
          queryKey: ["models-download-error-failed"],
          queryFn: vi
            .fn<() => Promise<SetupStatus>>()
            .mockResolvedValue(makeStatus({ models_state: "failed" })),
          request: vi.fn<() => Promise<SetupStatus>>().mockRejectedValue(error),
          onRequestError: suppressedError,
        }),
      { wrapper: wrapperFor(createTestQueryClient()) },
    );
    await act(async () => {
      await alreadyFailed.current.runRequest();
    });
    expect(suppressedError).not.toHaveBeenCalled();
    expect(alreadyFailed.current.requesting).toBe(false);
    unmountFailed();
  });
});
