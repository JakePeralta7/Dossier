import type { LucideIcon } from "lucide-react";
import type { ComponentType } from "react";

/** Where a route renders: inside the persistent AppShell, or full-viewport (shell: "none"). */
export type RouteShell = "app" | "none";

/** A route's lazy loader returning the page component (React.lazy compatible). */
export type RouteLoader = () => Promise<{ default: ComponentType }>;

/** Metadata for a top-level shell nav entry (and its command-palette row). */
export interface RouteNavMeta {
  /** Stable nav section id; detail routes reference this via navSection. */
  section: string;
  label: string;
  icon: LucideIcon;
  /** Ascending nav order (unique across nav entries). */
  order: number;
  /** Optional command-palette parent label; omitted renders a top-level command. */
  paletteParent?: string;
}

/**
 * Declared per-route accessibility contract. Task 9 declares the contract and
 * pins it in registry contract tests; feature suites continue to enforce the
 * underlying behavior (h1 heading, shell focus, Wrapped stepper keyboard,
 * review shortcuts, reduced motion and live regions).
 */
export interface RouteA11yContract {
  /** Page-level heading level (Dossier routes render exactly one h1). */
  headingLevel: 1 | 2 | 3;
  /** Focus destination after a client-side route change. */
  focusOnMount: "heading" | "self" | "none";
  /** Feature-local keyboard affordances beyond native controls. */
  keyboard: readonly string[];
  /** Motion policy for route-owned animated content. */
  motion: "respects-reduced-motion" | "none";
  /** Route-owned live-region politeness ("none" = only the shell region). */
  liveRegion: "polite" | "assertive" | "none";
}

/** Feature-local query option override declared on a route (defaults stay in query-client.ts). */
export interface QueryOverride {
  /** Stable description of the query affected (e.g. "setup.status"). */
  query: string;
  retry?: boolean;
  staleTime?: number;
}

/** Declared polling behavior for a route's queries (metadata only in Task 9). */
export interface QueryPollPreset {
  intervalMs: number;
  /** Query-key prefix or query name being polled. */
  target: string;
  /** Optional human description of the active condition. */
  condition?: string;
}

/**
 * Per-route query preset/override metadata. Query-key prefixes remain owned by
 * api/query-keys.ts and client defaults by api/query-client.ts; descriptors only
 * declare what their feature reads/overrides.
 */
export interface QueryPreset {
  id: string;
  /** Top-level QUERY_KEYS prefixes read by this feature. */
  keyRoots: readonly string[];
  poll?: QueryPollPreset;
  overrides?: readonly QueryOverride[];
}

/** Optional per-route copy/target for the generalized route error boundary. */
export interface RouteFailureMeta {
  message?: string;
  escapeLabel?: string;
  /** Escape path template; :param segments interpolate from the matched route. */
  escapeTo?: string;
}

/** Static route descriptor consumed by router.tsx and the shell nav/palette. */
export interface RouteFeature {
  /** Unique stable id (also the React.lazy page cache key). */
  id: string;
  /** Absolute route path; "/" is the index route. */
  path: string;
  shell: RouteShell;
  /** Present only for primary nav entries. */
  nav?: RouteNavMeta;
  /** Active nav section id for detail routes that have no nav entry of their own. */
  navSection?: string;
  capabilities: readonly string[];
  loader: RouteLoader;
  queryPreset: QueryPreset;
  a11y: RouteA11yContract;
  failure?: RouteFailureMeta;
}

function stripTrailingSlash(pathname: string): string {
  if (pathname.length > 1) {
    const trimmed = pathname.replace(/\/+$/, "");
    return trimmed || "/";
  }
  return pathname;
}

function pathSegments(pathname: string): string[] {
  return stripTrailingSlash(pathname).split("/").filter(Boolean);
}

/**
 * Match a pathname against the route descriptors' path patterns. Exact static
 * matches beat parameter matches when several patterns have the same segment
 * count.
 */
export function matchRouteFeature(
  features: readonly RouteFeature[],
  pathname: string,
): RouteFeature | undefined {
  const target = pathSegments(pathname);
  let best: RouteFeature | undefined;
  let bestStatic = -1;
  for (const feature of features) {
    const segments = pathSegments(feature.path);
    if (segments.length !== target.length) continue;
    let staticSegments = 0;
    let matches = true;
    for (let index = 0; index < segments.length; index += 1) {
      const expected = segments[index];
      const actual = target[index];
      if (expected.startsWith(":")) {
        if (!actual) {
          matches = false;
          break;
        }
      } else {
        staticSegments += 1;
        if (expected !== actual) {
          matches = false;
          break;
        }
      }
    }
    if (matches && staticSegments > bestStatic) {
      best = feature;
      bestStatic = staticSegments;
    }
  }
  return best;
}

/** Primary nav descriptors in rendered order (ascending nav.order). */
export function navFeatures(
  features: readonly RouteFeature[],
): Array<RouteFeature & { nav: RouteNavMeta }> {
  return features
    .filter((feature): feature is RouteFeature & { nav: RouteNavMeta } => feature.nav !== undefined)
    .sort((a, b) => a.nav.order - b.nav.order);
}

/**
 * Resolve the nav section descriptor for a pathname from route metadata:
 * matched routes use their nav.section or declared navSection; unmatched paths
 * fall back to the longest nav path prefix (preserving the pre-registry shell
 * behavior for unknown nested paths).
 */
export function resolveNavSectionFeature(
  features: readonly RouteFeature[],
  pathname: string,
): RouteFeature | undefined {
  const matched = matchRouteFeature(features, pathname);
  if (matched) {
    const sectionId = matched.nav?.section ?? matched.navSection;
    if (sectionId) {
      const section = features.find((feature) => feature.nav?.section === sectionId);
      if (section) return section;
    }
    if (matched.nav) return matched;
  }
  const target = stripTrailingSlash(pathname);
  if (target === "/") {
    return features.find((feature) => feature.nav !== undefined && feature.path === "/");
  }
  return features
    .filter(
      (feature) =>
        feature.nav !== undefined &&
        feature.path !== "/" &&
        (target === feature.path || target.startsWith(`${feature.path}/`)),
    )
    .sort((a, b) => b.path.length - a.path.length)[0];
}
