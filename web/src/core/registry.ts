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
 * Declared accessibility contract for a composed widget or slot (Wrapped
 * section, Settings operator card, Show tab, Episode workspace panel). Task 10
 * declares these per slot and pins them in widget contract tests; feature
 * suites continue to enforce the underlying behavior (heading levels, stepper
 * keyboard, reduced motion, live regions, labelled progressbars and status
 * text that never relies on color alone).
 */
export interface WidgetA11yContract {
  /** Heading level owned by the widget's own title. */
  headingLevel: 1 | 2 | 3;
  /** Keyboard affordances beyond native controls (e.g. "wrapped-stepper"). */
  keyboard: readonly string[];
  /** Motion policy for widget-owned animated content. */
  motion: "respects-reduced-motion" | "none";
  /** Widget-owned live-region politeness ("none" = no widget live region). */
  liveRegion: "polite" | "assertive" | "none";
}

/**
 * Declared per-route accessibility contract. Task 9 declares the contract and
 * pins it in registry contract tests; feature suites continue to enforce the
 * underlying behavior (h1 heading, shell focus, Wrapped stepper keyboard,
 * review shortcuts, reduced motion and live regions).
 */
export interface RouteA11yContract extends WidgetA11yContract {
  /** Focus destination after a client-side route change. */
  focusOnMount: "heading" | "self" | "none";
}

/**
 * Metadata for one page-composed widget slot. Slots are declared once per
 * feature with unique ids/orders; pages derive their rendered step list,
 * section cards, tabs or workspace panels from them. Feature-specific slot
 * types extend this with a render/rows function.
 */
export interface WidgetSlot<Context = unknown> {
  /** Stable feature-local slot id (also the rendered DOM id where applicable). */
  id: string;
  /** Visible label used for step navigation, tabs or card titles. */
  label: string;
  /** Ascending render order within the slot list. */
  order: number;
  /** Optional presence gate evaluated against the page-composition context. */
  when?: (context: Context) => boolean;
  /** Declared accessibility contract for this widget. */
  a11y: WidgetA11yContract;
}

/**
 * Resolve a declared slot list for a context: drop slots whose `when` gate is
 * false and order the survivors by ascending `order` without mutating the
 * declaration. Steps, tab lists and panel stacks all derive from this.
 */
export function resolveWidgetSlots<Context, Slot extends WidgetSlot<Context>>(
  slots: readonly Slot[],
  context: Context,
): Slot[] {
  return slots.filter((slot) => slot.when?.(context) ?? true).sort((a, b) => a.order - b.order);
}

/** Job statuses that keep a list active (poll-while-active predicate). */
const ACTIVE_JOB_STATUSES = new Set(["queued", "running"]);

/** True when at least one listed job is queued or running. */
export function hasActiveJobs(jobs: readonly { status: string }[] | null | undefined): boolean {
  return (jobs ?? []).some((job) => ACTIVE_JOB_STATUSES.has(job.status));
}

/** A two-tier poll-while-active cadence: fast while active, idle otherwise. */
export interface PollWhileActivePreset {
  /** Fast interval while a queued/running job exists. */
  intervalMs: number;
  /**
   * Idle interval once no active job remains. `false` stops polling entirely;
   * a number keeps a slow discovery tier (JobsPage auto-appear promise).
   */
  idleIntervalMs: number | false;
}

/**
 * Feature polling presets shared by route metadata and the query hooks.
 * These are per-feature overrides only: api/query-client.ts defaults and
 * api/query-keys.ts prefixes stay untouched.
 */
export const POLL_WHILE_ACTIVE = {
  /** JobsPage queue list: 4s fast tier, 10s slow discovery tier while idle. */
  jobsList: { intervalMs: 4000, idleIntervalMs: 10_000 },
  /** EpisodePage jobs hook: 2.5s while a job is active, stopped when idle. */
  episodeJobs: { intervalMs: 2500, idleIntervalMs: false },
} as const satisfies Record<string, PollWhileActivePreset>;

/** Resolve the active/idle cadence for a poll-while-active preset. */
export function pollWhileActive(preset: PollWhileActivePreset, active: boolean): number | false {
  return active ? preset.intervalMs : preset.idleIntervalMs;
}

/** Feature-local query option override declared on a route (defaults stay in query-client.ts). */
export interface QueryOverride {
  /** Stable description of the query affected (e.g. "setup.status"). */
  query: string;
  retry?: boolean;
  staleTime?: number;
}

/** Declared polling behavior for a route's queries (metadata for the hooks). */
export interface QueryPollPreset {
  intervalMs: number;
  /** Idle cadence once the active condition clears (`false` = stop polling). */
  idleIntervalMs?: number | false;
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
  const navPrefix = features
    .filter(
      (feature) =>
        feature.nav !== undefined &&
        feature.path !== "/" &&
        (target === feature.path || target.startsWith(`${feature.path}/`)),
    )
    .sort((a, b) => b.path.length - a.path.length)[0];
  if (navPrefix) return navPrefix;
  // Unknown nested episode paths (e.g. /episodes/abc/unknown) match no
  // declared route and no nav path, but the declared episode detail routes
  // under /episodes belong to the shows nav section; resolve to that owner
  // section for helper parity. The router wildcard still redirects the
  // unknown path itself — this only picks the highlighted nav section.
  const firstSegment = pathSegments(target)[0];
  if (firstSegment) {
    const owner = features.find(
      (feature) =>
        feature.navSection !== undefined && pathSegments(feature.path)[0] === firstSegment,
    );
    const ownerSection = owner?.navSection
      ? features.find((feature) => feature.nav?.section === owner.navSection)
      : undefined;
    if (ownerSection) return ownerSection;
  }
  if (target === "/episodes" || target.startsWith("/episodes/")) {
    return features.find((feature) => feature.nav?.section === "shows");
  }
  return undefined;
}
