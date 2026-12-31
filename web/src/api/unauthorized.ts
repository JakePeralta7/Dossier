import { createUnauthorizedSignal } from "@jakeperalta7/ui-components/lib/http";

/**
 * 401 unauthorized hook shared by the fetch client and the XHR upload helper.
 *
 * Kept in its own module so upload.ts can report a 401 without importing the
 * central client (which imports upload.ts). The router auth guard owns the
 * single registered handler and re-probes the session query.
 *
 * Backed by the shared single-flight signal so concurrent 401 responses
 * trigger the host handler once until the flight is reset.
 */
const unauthorizedSignal = createUnauthorizedSignal();
let currentHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  currentHandler = handler;
  unauthorizedSignal.setHandler(handler);
}

export function notifyUnauthorized(): void {
  unauthorizedSignal.notify();
}

/** Clear both the handler and the single-flight latch (test/session reset). */
export function resetUnauthorizedHandler(): void {
  currentHandler = null;
  unauthorizedSignal.dispose();
}

/** Clear only the single-flight latch so the next 401 notifies again. */
export function resetUnauthorizedSignal(): void {
  unauthorizedSignal.reset();
}

/**
 * Subscribe to unauthorized notifications (test/conformance adapter). The
 * shared signal supports a single handler; this replaces it and returns an
 * unsubscribe that clears it when still active.
 */
export function subscribeUnauthorized(handler: () => void): () => void {
  currentHandler = handler;
  unauthorizedSignal.setHandler(handler);
  return () => {
    if (currentHandler === handler) {
      currentHandler = null;
      unauthorizedSignal.setHandler(null);
    }
  };
}
