import { Breadcrumbs, ErrorBoundary, Loading } from "@ui";
import { lazy, Suspense, useEffect, useState } from "react";
import { Navigate, Outlet, Route, Routes, useLocation, useParams } from "react-router-dom";
import { api } from "./api/client";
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

/** Loading state for the lazy editor chunk, with the same trail the loaded page shows. */
function EditorLoadingFallback() {
  const { id } = useParams<{ id: string }>();
  return (
    <div className="flex h-dvh flex-col bg-bg-app">
      <div className="border-b border-border bg-bg-surface px-page-x py-1.5">
        <Breadcrumbs
          items={[
            { label: "Shows", to: "/shows" },
            { label: "Show", to: "/shows" },
            { label: "Needs season", to: "/shows" },
            { label: "Episode", to: id ? `/episodes/${id}` : "/shows" },
            { label: "Editor" },
          ]}
        />
      </div>
      <Loading fullPage label="Opening the editor…" />
    </div>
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
  const [incomplete, setIncomplete] = useState(false);

  useEffect(() => {
    let alive = true;
    api
      .setupStatus()
      .then((status) => {
        if (alive && !status.setup_complete) setIncomplete(true);
      })
      .catch(() => {
        // Completed (404 lockout) or status unavailable: do not redirect.
      });
    return () => {
      alive = false;
    };
  }, []);

  if (incomplete && location.pathname !== "/settings") {
    return <Navigate to="/settings" replace />;
  }
  return <Outlet />;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<SetupGuard />}>
        <Route
          path="episodes/:id/editor"
          element={
            <ErrorBoundary>
              <Suspense fallback={<EditorLoadingFallback />}>
                <EditorPage />
              </Suspense>
            </ErrorBoundary>
          }
        />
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
