import { useQuery } from "@tanstack/react-query";
import { Breadcrumbs, Button, ErrorBoundary, Loading, Skeleton } from "@ui";
import { RefreshCw, TriangleExclamationPoint } from "lucide-react";
import { type ComponentType, type LazyExoticComponent, lazy, Suspense, useState } from "react";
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
import { routeFeatures } from "./core/features";
import type { RouteFeature } from "./core/registry";

// React.lazy at module top level: every route descriptor becomes one stable
// lazy component, so route re-renders never remount a loaded page.
const lazyPages = new Map<string, LazyExoticComponent<ComponentType>>(
  routeFeatures.map((feature) => [feature.id, lazy(feature.loader)]),
);

function pageFor(feature: RouteFeature): LazyExoticComponent<ComponentType> {
  const page = lazyPages.get(feature.id);
  if (!page) {
    throw new Error(`No lazy page registered for route feature "${feature.id}"`);
  }
  return page;
}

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

/** Generic Suspense fallback for lazily loaded shell routes. */
export function RouteLoadingFallback({ feature }: { feature: RouteFeature }) {
  if (feature.id === "editor") {
    return <EditorLoadingFallback />;
  }
  return (
    <div className="flex min-h-75 items-center justify-center p-8">
      <Loading label="Loading page…" />
    </div>
  );
}

const DEFAULT_FAILURE_MESSAGE = "This page could not finish loading. Try again, or go back.";
const DEFAULT_ESCAPE_LABEL = "Back to dashboard";
const DEFAULT_ESCAPE_TO = "/";

function resolveEscape(
  feature: RouteFeature,
  params: Readonly<Record<string, string | undefined>>,
): { label: string; to: string } | null {
  const label = feature.failure?.escapeLabel ?? DEFAULT_ESCAPE_LABEL;
  const template = feature.failure?.escapeTo ?? DEFAULT_ESCAPE_TO;
  let missing = false;
  const to = template.replace(/:([A-Za-z0-9_]+)/g, (_match, key: string) => {
    const value = params[key];
    if (!value) {
      missing = true;
      return "";
    }
    return encodeURIComponent(value);
  });
  return missing ? null : { label, to };
}

export interface RouteBoundaryProps {
  feature: RouteFeature;
  page: LazyExoticComponent<ComponentType>;
}

/**
 * Generalized error + loading boundary for every lazily loaded route (the
 * former EditorRouteBoundary): an alert with the route's copy, "Try again"
 * that advances the ErrorBoundary reset key, and an escape link back to the
 * feature's parent route (path params interpolated from the matched route;
 * omitted when a needed param is absent).
 */
export function RouteBoundary({ feature, page: Page }: RouteBoundaryProps) {
  const params = useParams();
  const navigate = useNavigate();
  const [attempt, setAttempt] = useState(0);
  const escapeTarget = resolveEscape(feature, params);
  const message = feature.failure?.message ?? DEFAULT_FAILURE_MESSAGE;
  const fallback = (
    <div role="alert" className="flex min-h-75 items-center justify-center p-8">
      <div className="w-full max-w-md rounded-lg border border-border bg-bg-surface p-6 text-center shadow-sm">
        <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-danger-500/10">
          <TriangleExclamationPoint size={24} className="text-danger-500" aria-hidden />
        </div>
        <h2 className="mb-2 text-lg font-semibold text-fg">Couldn't load this page</h2>
        <p className="mb-4 text-sm text-fg-muted">{message}</p>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <Button
            variant="primary"
            className="touch-target"
            onClick={() => setAttempt((value) => value + 1)}
            startIcon={<RefreshCw size={14} aria-hidden />}
          >
            Try again
          </Button>
          {escapeTarget ? (
            <Button
              variant="secondary"
              className="touch-target"
              onClick={() => navigate(escapeTarget.to)}
            >
              {escapeTarget.label}
            </Button>
          ) : null}
        </div>
      </div>
    </div>
  );
  return (
    <ErrorBoundary resetKeys={[attempt]} fallback={fallback}>
      <Suspense fallback={<RouteLoadingFallback feature={feature} />}>
        <Page />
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

function routerPath(feature: RouteFeature): string {
  return feature.path === "/" ? "" : feature.path.replace(/^\//, "");
}

function routeElement(feature: RouteFeature) {
  // Key by feature id so a route change always gets a fresh boundary/error
  // state instead of reconciling one route's failure into another route.
  return <RouteBoundary key={feature.id} feature={feature} page={pageFor(feature)} />;
}

export function AppRoutes() {
  const shellNone = routeFeatures.filter((feature) => feature.shell === "none");
  const shellApp = routeFeatures.filter((feature) => feature.shell === "app");
  return (
    <Routes>
      <Route element={<SetupGuard />}>
        {shellNone.map((feature) => (
          <Route key={feature.id} path={routerPath(feature)} element={routeElement(feature)} />
        ))}
        <Route element={<AppShell />}>
          {shellApp.map((feature) =>
            feature.path === "/" ? (
              <Route key={feature.id} index element={routeElement(feature)} />
            ) : (
              <Route key={feature.id} path={routerPath(feature)} element={routeElement(feature)} />
            ),
          )}
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
