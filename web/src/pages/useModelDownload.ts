import { type QueryKey, type UseQueryResult, useMutation, useQuery } from "@tanstack/react-query";
import { type RefObject, useEffect, useRef, useState } from "react";
import type { SetupStatus } from "../api/types";
import { MODELS_POLL_MS, modelsStateOf } from "./settingsShared";

function defaultShouldStopPolling(next: SetupStatus, inFlight: boolean): boolean {
  const state = modelsStateOf(next);
  return (
    state === "complete" ||
    state === "failed" ||
    state === "partial" ||
    (state === "not_started" && !inFlight)
  );
}

function defaultShouldStopAfterResult(result: SetupStatus): boolean {
  const state = modelsStateOf(result);
  return state === "complete" || state === "failed" || state === "partial";
}

export interface UseModelDownloadOptions<TVars> {
  status: SetupStatus;
  onStatus: (next: SetupStatus) => void;
  queryKey: QueryKey;
  queryFn: (signal: AbortSignal) => Promise<SetupStatus>;
  /** Perform the completion/download request that updates the model state. */
  request: (vars: TVars) => Promise<SetupStatus>;
  /** Pause the polling query (for example once the completion panel shows). */
  disabled?: boolean;
  /** Passed to the polling query; omitted uses the client's retry policy. */
  retry?: boolean;
  /**
   * Decide whether freshly polled status data ends polling. `inFlight` is true
   * while a completion/download request is running.
   */
  shouldStopPolling?: (next: SetupStatus, inFlight: boolean) => boolean;
  /** Decide whether a request result ends polling. */
  shouldStopAfterResult?: (result: SetupStatus) => boolean;
  /** Called after each new polled status is applied (before stopping). */
  onPolled?: (next: SetupStatus) => void;
  /** Return true to stop polling on a poll error (for example a 404 lockout). */
  onPollError?: (error: unknown) => boolean;
  onRequestStart?: () => void;
  onRequestSuccess?: (result: SetupStatus) => void;
  onRequestError?: (error: unknown) => void;
}

export interface UseModelDownloadResult<TVars> {
  polling: boolean;
  requesting: boolean;
  latestRef: RefObject<SetupStatus>;
  pollQuery: UseQueryResult<SetupStatus>;
  runRequest: (vars: TVars) => Promise<void>;
}

/**
 * Shared model-artifact download lifecycle for the setup wizard and settings
 * model-artifacts card: status polling (`MODELS_POLL_MS`), in-flight request
 * tracking, latest-status ref, terminal transitions and request cleanup.
 */
export function useModelDownload<TVars = void>({
  status,
  onStatus,
  queryKey,
  queryFn,
  request,
  disabled = false,
  retry,
  shouldStopPolling = defaultShouldStopPolling,
  shouldStopAfterResult = defaultShouldStopAfterResult,
  onPolled,
  onPollError,
  onRequestStart,
  onRequestSuccess,
  onRequestError,
}: UseModelDownloadOptions<TVars>): UseModelDownloadResult<TVars> {
  const [polling, setPolling] = useState(false);
  const [requesting, setRequesting] = useState(false);
  const inFlightRef = useRef(false);
  const latestRef = useRef<SetupStatus>(status);
  const syncedRef = useRef<SetupStatus | null>(null);
  const handlersRef = useRef({ onStatus, shouldStopPolling, onPolled, onPollError });
  handlersRef.current = { onStatus, shouldStopPolling, onPolled, onPollError };

  const shouldPoll = !disabled && (polling || modelsStateOf(status) === "downloading");

  const pollQuery = useQuery({
    queryKey,
    queryFn: ({ signal }) => queryFn(signal),
    enabled: shouldPoll,
    refetchInterval: shouldPoll ? MODELS_POLL_MS : false,
    ...(retry === undefined ? {} : { retry }),
  });

  useEffect(() => {
    const next = pollQuery.data;
    if (next) {
      if (syncedRef.current === next) return;
      syncedRef.current = next;
      latestRef.current = next;
      const handlers = handlersRef.current;
      handlers.onStatus(next);
      handlers.onPolled?.(next);
      if (handlers.shouldStopPolling(next, inFlightRef.current)) {
        setPolling(false);
      }
    } else if (pollQuery.error && handlersRef.current.onPollError?.(pollQuery.error)) {
      setPolling(false);
    }
  }, [pollQuery.data, pollQuery.error]);

  useEffect(
    () => () => {
      inFlightRef.current = false;
    },
    [],
  );

  const requestMutation = useMutation({
    mutationFn: (vars: TVars) => request(vars),
  });

  const runRequest = async (vars: TVars): Promise<void> => {
    inFlightRef.current = true;
    setRequesting(true);
    setPolling(true);
    onRequestStart?.();
    try {
      const result = await requestMutation.mutateAsync(vars);
      latestRef.current = result;
      onStatus(result);
      onRequestSuccess?.(result);
      if (shouldStopAfterResult(result)) {
        setPolling(false);
      }
    } catch (error) {
      if (latestRef.current.models_state !== "failed") {
        onRequestError?.(error);
      }
    } finally {
      inFlightRef.current = false;
      setRequesting(false);
    }
  };

  return { polling, requesting, latestRef, pollQuery, runRequest };
}
