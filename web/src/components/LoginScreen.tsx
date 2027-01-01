import { Alert, Button, FirstRunShell } from "@ui";
import { useLocation } from "react-router-dom";

/**
 * Client-side mirror of the backend's next-target validation: only an
 * absolute local path survives; login/callback paths and anything suspicious
 * fall back to "/". The backend validates again when the callback redirects.
 */
export function validateNextPath(raw: string): string {
  if (!raw?.startsWith("/") || raw.startsWith("//") || raw.includes("\\")) {
    return "/";
  }
  for (const char of raw) {
    const code = char.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return "/";
  }
  const path = raw.split(/[?#]/, 1)[0] ?? "/";
  if (path === "/login" || path.startsWith("/login/") || path.startsWith("/api/auth/oidc")) {
    return "/";
  }
  return raw;
}

/**
 * Full-page login link preserving the current local path and query as next.
 * The backend redirects straight to `next` after the callback, so the router
 * path must carry the SPA's base prefix (`/ui/`) to land on a served route.
 */
export function loginHrefFor(next: string): string {
  const validated = validateNextPath(next);
  const base = (import.meta.env.BASE_URL ?? "/").replace(/\/+$/, "");
  const target =
    !base || base === "/" ? validated : validated === "/" ? `${base}/` : `${base}${validated}`;
  return `/api/auth/oidc/login?next=${encodeURIComponent(target)}`;
}

export interface LoginScreenProps {
  /** Optional local error copy (e.g. a failed logout or sign-in attempt). */
  error?: string | null;
}

/**
 * Sign-in gate shown when auth is enabled and the session is unauthenticated.
 * The action is a full-page navigation to the backend OIDC start route; the
 * callback restores the original local path. Generic copy only, no issuer
 * branding.
 */
export function LoginScreen({ error }: LoginScreenProps) {
  const location = useLocation();
  const authError = new URLSearchParams(location.search).get("auth_error");
  const message = error ?? (authError ? "Single sign-on could not be completed. Try again." : null);
  const href = loginHrefFor(`${location.pathname}${location.search}`);

  return (
    <FirstRunShell appName="Dossier" title="Sign in">
      <div className="space-y-4">
        <p className="text-sm text-fg-muted">
          Sign in to Dossier with your organization account to continue.
        </p>
        {message ? (
          <Alert variant="error" role="alert">
            {message}
          </Alert>
        ) : null}
        <Button asChild variant="primary" className="w-full touch-target">
          <a href={href}>Continue with single sign-on</a>
        </Button>
      </div>
    </FirstRunShell>
  );
}
