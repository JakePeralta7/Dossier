import {
  describeHttpClientContract,
  type HttpConformanceFetchMock,
} from "@jakeperalta7/ui-components/test/http-conformance";
import { afterAll, beforeAll, vi } from "vitest";
import {
  getCsrfToken,
  request,
  resetUnauthorizedSignal,
  setCsrfRefreshHandler,
  setCsrfToken,
  subscribeUnauthorized,
} from "./client";

// The shared suite installs its own responses per case and resets this mock
// between cases, so it must start without a default implementation.
const fetchMock = vi.fn() as unknown as HttpConformanceFetchMock;

beforeAll(() => {
  vi.stubGlobal("fetch", fetchMock);
});

afterAll(() => {
  vi.unstubAllGlobals();
  setCsrfToken(null);
  setCsrfRefreshHandler(null);
});

describeHttpClientContract({
  request: (input, init) =>
    request(input as Parameters<typeof request>[0], init as Parameters<typeof request>[1]),
  setCsrfToken: (token) => {
    setCsrfToken(token);
    // Dossier's CSRF refresh normally re-probes /api/auth/session (token-store,
    // not a cookie). The shared suite has no session endpoint, so refresh with
    // the token it just installed while keeping the one-shot retry contract.
    setCsrfRefreshHandler(async () => getCsrfToken());
  },
  fetchMock,
  timeoutMs: 30_000,
  csrf: { retries: true },
  unauthorized: {
    subscribe: subscribeUnauthorized,
    reset: resetUnauthorizedSignal,
  },
});
