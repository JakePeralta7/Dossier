/**
 * In-memory CSRF token store for the OIDC session.
 *
 * Dossier's CSRF token is minted by the backend session probe (`/api/auth/session`)
 * and changes whenever the session changes, so it is intentionally a token-store
 * (not a cookie read like `cookieValue`): the server owns token issuance and the
 * SPA only echoes the current probe value on mutating requests. It is never
 * persisted: it lives only for the lifetime of the tab. With authentication
 * disabled the token stays null and no header is sent, preserving the pre-auth
 * client behavior exactly.
 */
let csrfToken: string | null = null;

export function getCsrfToken(): string | null {
  return csrfToken;
}

export function setCsrfToken(token: string | null | undefined): void {
  csrfToken = token ?? null;
}
