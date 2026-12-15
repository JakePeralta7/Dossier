import { useQuery } from "@tanstack/react-query";
import { Breadcrumbs, Button, ErrorBoundary, Loading, Skeleton } from "@ui";
import { RefreshCw, TriangleExclamationPoint } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import {
  Navigate,
  Outlet,
  Route,
  Routes,
  useLocation,
  useNavigate,
  useParams,
} from "react-router-dom";
import { api } from "./api/client";
import { QUERY_KEYS } from "./api/query-keys";
import { AppShell } from "./components/AppShell";
import { DashboardPage } from "./pages/DashboardPage";
import { EpisodePage } from "./pages/EpisodePage";
import { JobsPage } from "./pages/JobsPage";
import { MappingPage } from "./pages/MappingPage";
import { ModelsPage } from "./pages/ModelsPage";
import { PeoplePage } from "./pages/PeoplePage";
import { SettingsPage } from "./pages/SettingsPage";
import { ShowPage } from "./pages/ShowPage";
import { ShowsPage } from "./pages/ShowsPage";

// Lazy so the editor bridge code stays out of the main bundle; the route
// renders full-viewport outside AppShell.
const EditorPage = lazy(() =>
  import("./features/editor/EditorPage").then((module) => ({ default: module.EditorPage })),
);

/**
 * Loading state for the lazy editor chunk, with the same trail the loaded
 * page shows. The pulse skeleton mirrors the editor's header/content shape
 * (decorative, aria-hidden) while the Loading status announces the wait, so
 * a slow chunk is a shaped placeholder rather than a spinner-only dead end.
 */
export function EditorLoadingFallback() {
  const { id } = useParams<{ id: string }>();
  return (
    <div className="flex h-dvh flex-col bg-bg-app">
      <header className="border-b border-border bg-bg-surface px-page-x py-1.5">
        <Breadcrumbs
          items={[
            { label: "Shows", to: "/shows" },
            { label: "Show", to: "/shows" },
            { label: "Needs season", to: "/shows" },
            { label: "Episode", to: id ? `/episodes/${id}` : "/shows" },
            { label: "Editor" },
          ]}
        />
      </header>
      <main
        aria-busy="true"
        aria-label="Editor content"
        className="min-h-0 flex-1 overflow-hidden px-page-x py-6"
      >
        <div aria-hidden="true" className="mx-auto w-full max-w-7xl space-y-6">
          <Skeleton lines={2} height="h-9" />
          <div className="grid gap-6 md:grid-cols-2">
            <div className="h-48 animate-pulse rounded-lg bg-bg-muted" />
            <div className="h-48 animate-pulse rounded-lg bg-bg-muted" />
          </div>
        </div>
      </main>
      <Loading label="Opening the editor…" />
    </div>
  );
}

/**
 * Error surface for the lazy editor route. "Try again" retries the render by
 * advancing the ErrorBoundary reset key; "Back to episode" escapes a chunk
 * that keeps failing after a deploy instead of looping on the retry.
 */
export function EditorRouteBoundary() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [attempt, setAttempt] = useState(0);
  const fallback = (
    <div role="alert" className="flex min-h-75 items-center justify-center p-8">
      <div className="w-full max-w-md rounded-lg border border-border bg-bg-surface p-6 text-center shadow-sm">
        <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-danger-500/10">
          <TriangleExclamationPoint size={24} className="text-danger-500" aria-hidden />
        </div>
        <h2 className="mb-2 text-lg font-semibold text-fg">Couldn't load this page</h2>
        <p className="mb-4 text-sm text-fg-muted">
          This page could not finish loading. Try again, or go back to the episode.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <Button
            variant="primary"
            className="touch-target"
            onClick={() => setAttempt((value) => value + 1)}
            startIcon={<RefreshCw size={14} aria-hidden />}
          >
            Try again
          </Button>
          {id ? (
            <Button
              variant="secondary"
              className="touch-target"
              onClick={() => navigate(`/episodes/${id}`)}
            >
              Back to episode
            </Button>
          ) : null}
        </div>
      </div>
    </div>
  );
  return (
    <ErrorBoundary resetKeys={[attempt]} fallback={fallback}>
      <Suspense fallback={<EditorLoadingFallback />}>
        <EditorPage />
      </Suspense>
    </ErrorBoundary>
  );
}

/**
 * First-run redirect guard: while setup is incomplete, the only useful
 * page is the wizard, which lives at /settings - send every other route
 * there. A 404 from /setup/status means setup already completed (the
 * route locks out), and any other failure leaves routing untouched so a
 * transient status error never traps the operator on a blank page.
 */
function SetupGuard() {
  const location = useLocation();
  const { data: status } = useQuery({
    queryKey: QUERY_KEYS.setup.status(),
    queryFn: ({ signal }) => api.setupStatus(signal),
  });
  // Completed (404 lockout) or status unavailable: data stays undefined and we
  // do not redirect.
  const incomplete = status ? !status.setup_complete : false;

  if (incomplete && location.pathname !== "/settings") {
    return <Navigate to="/settings" replace />;
  }
  return <Outlet />;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<SetupGuard />}>
        <Route path="episodes/:id/editor" element={<EditorRouteBoundary />} />
        <Route element={<AppShell />}>
          <Route index element={<DashboardPage />} />
          <Route path="shows" element={<ShowsPage />} />
          <Route path="shows/:id" element={<ShowPage />} />
          <Route path="shows/:id/people" element={<PeoplePage />} />
          <Route path="episodes/:id" element={<EpisodePage />} />
          <Route path="episodes/:id/mapping" element={<MappingPage />} />
          <Route path="jobs" element={<JobsPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="settings" element={<SettingsPage />} />
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
