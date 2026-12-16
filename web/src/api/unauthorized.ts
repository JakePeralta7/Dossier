/**
 * 401 unauthorized hook shared by the fetch client and the XHR upload helper.
 *
 * Kept in its own module so upload.ts can report a 401 without importing the
 * central client (which imports upload.ts). The router auth guard owns the
 * single registered handler and re-probes the session query.
 */
type UnauthorizedHandler = () => void;
let unauthorizedHandler: UnauthorizedHandler | null = null;

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  unauthorizedHandler = handler;
}

export function notifyUnauthorized(): void {
  unauthorizedHandler?.();
}

export function resetUnauthorizedHandler(): void {
  unauthorizedHandler = null;
}
