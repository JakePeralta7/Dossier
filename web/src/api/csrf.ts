/**
 * In-memory CSRF token store for the OIDC session.
 *
 * The token is minted by the backend session probe and changes whenever the
 * session changes, so it is never persisted: it lives only for the lifetime of
 * the tab. With authentication disabled the token stays null and no header is
 * sent, preserving the pre-auth client behavior exactly.
 */
let csrfToken: string | null = null;

export function getCsrfToken(): string | null {
  return csrfToken;
}

export function setCsrfToken(token: string | null | undefined): void {
  csrfToken = token ?? null;
}

export function clearCsrfToken(): void {
  csrfToken = null;
}
