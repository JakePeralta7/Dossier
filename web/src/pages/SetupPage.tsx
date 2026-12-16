import { useQuery } from "@tanstack/react-query";
import { Alert, Button, FirstRunShell, Loading } from "@ui";
import { Cog } from "lucide-react";
import { Navigate } from "react-router-dom";
import { api } from "../api/client";
import { ApiError } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import { SetupWizard } from "./SetupWizard";

/**
 * Standalone first-run setup page at `/setup`.
 *
 * While setup is incomplete it renders the existing wizard on the full-page
 * `FirstRunShell` variant. Once setup completes (the status endpoint answers
 * 404 after the token locks out, or reports `setup_complete`) it redirects to
 * the dashboard. Backend setup endpoints, tokens and loopback guards are
 * unchanged; this is only the UI surface move out of `/settings`.
 */
export function SetupPage() {
  const setupQuery = useQuery({
    queryKey: QUERY_KEYS.setup.status(),
    queryFn: ({ signal }) => api.setupStatus(signal),
    retry: false,
  });

  if (setupQuery.isPending) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-bg-app p-8">
        <Loading label="Checking setup…" />
      </div>
    );
  }

  // A 404 means setup already completed and the setup routes locked out.
  const complete =
    (setupQuery.error instanceof ApiError && setupQuery.error.status === 404) ||
    setupQuery.data?.setup_complete === true;
  if (complete) {
    return <Navigate to="/" replace />;
  }

  if (setupQuery.error || !setupQuery.data) {
    return (
      <FirstRunShell
        appName="Dossier"
        title="First-run setup"
        icon={<Cog size={22} aria-hidden />}
        variant="page"
      >
        <div className="space-y-3">
          <Alert variant="error" role="alert">
            Could not load setup status. Check the API connection and try again.
          </Alert>
          <Button variant="secondary" onClick={() => void setupQuery.refetch()}>
            Try again
          </Button>
        </div>
      </FirstRunShell>
    );
  }

  return <SetupWizard status={setupQuery.data} variant="page" />;
}
