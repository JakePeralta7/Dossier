import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "./errors";

/**
 * TanStack Query defaults (fleet convention, cf. Plogger/Dispatch):
 * - staleTime 30_000: remounts within 30s reuse the cache; mutations invalidate.
 * - refetchOnWindowFocus false: refresh arrives via invalidation, retry, or the
 *   explicit polling intervals the pages already use.
 * - retry: shouldRetryQuery - 4xx ApiErrors never retry (validation/permission/
 *   not-found are terminal); transient failures (5xx/network/timeout) retry at
 *   most twice.
 * - mutations never retry (writes must not replay).
 * No devtools dependency or provider.
 */
export function shouldRetryQuery(failureCount: number, error: Error): boolean {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) {
    return false;
  }
  return failureCount < 2;
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 30_000,
        refetchOnWindowFocus: false,
        retry: shouldRetryQuery,
      },
      mutations: {
        retry: false,
      },
    },
  });
}

/** Single module-level client shared by the app root provider. */
export const queryClient = createQueryClient();
