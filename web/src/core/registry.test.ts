import { describe, expect, it } from "vitest";
import { routeFeatures } from "./features";
import {
  focusOnMountFor,
  hasActiveJobs,
  matchRouteFeature,
  navFeatures,
  POLL_WHILE_ACTIVE,
  pollWhileActive,
  type RouteFeature,
  resolveNavSectionFeature,
  resolveWidgetSlots,
  type WidgetA11yContract,
  type WidgetSlot,
} from "./registry";

const descriptorSources = import.meta.glob("../features/*/route.tsx", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

const byId = Object.fromEntries(routeFeatures.map((feature) => [feature.id, feature])) as Record<
  string,
  RouteFeature
>;

describe("route registry contract", () => {
  it("registers every required route exactly once with pinned paths and shells", () => {
    expect(routeFeatures.map((feature) => feature.id)).toEqual([
      "models",
      "jobs",
      "dashboard",
      "shows",
      "people",
      "show",
      "episode",
      "mapping",
      "setup",
      "settings",
      "editor",
    ]);
    expect(new Set(routeFeatures.map((feature) => feature.id)).size).toBe(routeFeatures.length);
    expect(new Set(routeFeatures.map((feature) => feature.path)).size).toBe(routeFeatures.length);
    expect(Object.fromEntries(routeFeatures.map((feature) => [feature.id, feature.path]))).toEqual({
      dashboard: "/",
      shows: "/shows",
      show: "/shows/:id",
      people: "/shows/:id/people",
      episode: "/episodes/:id",
      mapping: "/episodes/:id/mapping",
      editor: "/episodes/:id/editor",
      setup: "/setup",
      jobs: "/jobs",
      models: "/models",
      settings: "/settings",
    });
    expect(routeFeatures.filter((feature) => feature.shell === "none").map((f) => f.id)).toEqual([
      "setup",
      "editor",
    ]);
    for (const feature of routeFeatures) {
      expect(feature.shell, feature.id).toMatch(/^(app|none)$/);
      expect(feature.capabilities.length, feature.id).toBeGreaterThan(0);
      expect(new Set(feature.capabilities).size, feature.id).toBe(feature.capabilities.length);
    }
  });

  it("pins the nav labels, order, sections and palette parents to the pre-registry shell", () => {
    const nav = navFeatures(routeFeatures);
    expect(
      nav.map((feature) => [
        feature.path,
        feature.nav.label,
        feature.nav.order,
        feature.nav.section,
        feature.nav.paletteParent ?? null,
      ]),
    ).toEqual([
      ["/", "Dashboard", 10, "dashboard", null],
      ["/shows", "Shows", 20, "shows", "Shows"],
      ["/jobs", "Jobs", 30, "jobs", "Jobs"],
      ["/models", "Models", 40, "models", "Models"],
      ["/settings", "Settings", 50, "settings", "Settings"],
    ]);
    expect(new Set(nav.map((feature) => feature.nav.order)).size).toBe(nav.length);
    expect(new Set(nav.map((feature) => feature.nav.section)).size).toBe(nav.length);
  });

  it("resolves every nav section reference to a primary nav route", () => {
    const navSections = new Set(navFeatures(routeFeatures).map((feature) => feature.nav.section));
    for (const feature of routeFeatures) {
      if (feature.nav) {
        expect(navSections.has(feature.nav.section), feature.id).toBe(true);
      }
      if (!feature.nav && feature.shell === "app") {
        // Every non-nav detail route inside the shell declares which nav
        // section owns it. Full-screen surfaces (/setup) have no nav.
        expect(feature.navSection, feature.id).toBeDefined();
      }
      if (feature.navSection) {
        expect(navSections.has(feature.navSection), feature.id).toBe(true);
      }
    }
    expect(resolveNavSectionFeature(routeFeatures, "/shows")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/shows/abc")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/shows/abc/people")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/episodes/abc")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/episodes/abc/mapping")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/episodes/abc/editor")?.id).toBe("shows");
    // Unknown nested episode paths match no declared route, yet still
    // resolve to the shows section (helper parity; router wildcard redirects).
    expect(resolveNavSectionFeature(routeFeatures, "/episodes/abc/not-a-real-tab")?.id).toBe(
      "shows",
    );
    expect(resolveNavSectionFeature(routeFeatures, "/episodes/abc/editor/extra")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/episodes")?.id).toBe("shows");
    expect(resolveNavSectionFeature(routeFeatures, "/jobs")?.id).toBe("jobs");
    expect(resolveNavSectionFeature(routeFeatures, "/unknown/path")).toBeUndefined();
  });

  it("matches parameter routes before falling back to nav-prefix resolution", () => {
    expect(matchRouteFeature(routeFeatures, "/")?.id).toBe("dashboard");
    expect(matchRouteFeature(routeFeatures, "/shows")?.id).toBe("shows");
    expect(matchRouteFeature(routeFeatures, "/shows/abc-123")?.id).toBe("show");
    expect(matchRouteFeature(routeFeatures, "/shows/abc-123/people")?.id).toBe("people");
    expect(matchRouteFeature(routeFeatures, "/episodes/abc-123")?.id).toBe("episode");
    expect(matchRouteFeature(routeFeatures, "/episodes/abc-123/mapping")?.id).toBe("mapping");
    expect(matchRouteFeature(routeFeatures, "/episodes/abc-123/editor")?.id).toBe("editor");
    expect(matchRouteFeature(routeFeatures, "/shows/abc-123/unknown")).toBeUndefined();
  });

  it("resolves the declared focus policy for each route path", () => {
    expect(focusOnMountFor(routeFeatures, "/jobs")).toBe("heading");
    expect(focusOnMountFor(routeFeatures, "/episodes/abc/mapping")).toBe("heading");
    expect(focusOnMountFor(routeFeatures, "/unknown/path")).toBe("heading");
    for (const feature of routeFeatures) {
      expect(focusOnMountFor(routeFeatures, feature.path), feature.id).toBe(
        feature.a11y.focusOnMount,
      );
    }
  });

  it("keeps page modules out of route descriptor static imports", () => {
    const entries = Object.entries(descriptorSources);
    expect(entries).toHaveLength(routeFeatures.length);
    for (const [path, source] of entries) {
      const dynamicImports = [...source.matchAll(/import\s*\(\s*["']([^"']+)["']\s*\)/g)];
      expect(dynamicImports.length, path).toBeGreaterThan(0);
      for (const [, target] of dynamicImports) {
        expect(target, path).toMatch(/^(\.\.\/\.\.\/pages\/|\.\/EditorPage$)/);
      }
      // Strip the dynamic loader imports; any static import of a page (or
      // require call) means the code split is fake. Only type/icon imports are
      // allowed in descriptor modules.
      const withoutDynamic = source.replace(/import\s*\(\s*["'][^"']+["']\s*\)/g, "import()");
      const staticSpecifiers = [...withoutDynamic.matchAll(/\bfrom\s+["']([^"']+)["']/g)].map(
        (match) => match[1],
      );
      for (const specifier of staticSpecifiers) {
        expect(specifier, path).toMatch(/^(lucide-react|\.\.\/\.\.\/core\/registry)$/);
      }
      expect(withoutDynamic, path).not.toMatch(/\brequire\s*\(/);
    }
  });

  it("gives every descriptor a loader that resolves to a component default export", async () => {
    for (const feature of routeFeatures) {
      expect(typeof feature.loader, feature.id).toBe("function");
      const module = await feature.loader();
      expect(typeof module.default, feature.id).toBe("function");
    }
  });

  it("declares a complete a11y contract per route with high-risk semantics pinned", () => {
    for (const feature of routeFeatures) {
      expect(feature.a11y.headingLevel, feature.id).toBe(1);
      expect(["heading", "self", "none"], feature.id).toContain(feature.a11y.focusOnMount);
      expect(feature.a11y.keyboard, feature.id).toBeInstanceOf(Array);
      expect(["respects-reduced-motion", "none"], feature.id).toContain(feature.a11y.motion);
      expect(["polite", "assertive", "none"], feature.id).toContain(feature.a11y.liveRegion);
    }
    expect(byId.episode.a11y.keyboard).toContain("wrapped-stepper");
    expect(byId.show.a11y.keyboard).toContain("wrapped-stepper");
    expect(byId.episode.a11y.motion).toBe("respects-reduced-motion");
    expect(byId.show.a11y.motion).toBe("respects-reduced-motion");
    expect(byId.mapping.a11y.keyboard).toContain("review-shortcuts");
    expect(byId.mapping.a11y.liveRegion).toBe("polite");
  });

  it("declares route-owned query presets over frozen QUERY_KEYS roots", () => {
    const allowedRoots = new Set([
      "setup",
      "settings",
      "readyz",
      "dashboard",
      "shows",
      "episodes",
      "jobs",
      "people",
      "models",
    ]);
    for (const feature of routeFeatures) {
      expect(feature.queryPreset.id.length, feature.id).toBeGreaterThan(0);
      expect(new Set(feature.queryPreset.keyRoots).size, feature.id).toBe(
        feature.queryPreset.keyRoots.length,
      );
      for (const root of feature.queryPreset.keyRoots) {
        expect(allowedRoots.has(root), `${feature.id}: ${root}`).toBe(true);
      }
      if (feature.queryPreset.poll) {
        expect(feature.queryPreset.poll.intervalMs, feature.id).toBeGreaterThan(0);
        expect(feature.queryPreset.poll.target.length, feature.id).toBeGreaterThan(0);
        if (feature.queryPreset.poll.idleIntervalMs !== undefined) {
          expect(
            feature.queryPreset.poll.idleIntervalMs === false ||
              (typeof feature.queryPreset.poll.idleIntervalMs === "number" &&
                feature.queryPreset.poll.idleIntervalMs > 0),
            feature.id,
          ).toBe(true);
        }
      }
    }
    expect(byId.jobs.queryPreset.poll?.intervalMs).toBe(4000);
    expect(byId.episode.queryPreset.poll?.intervalMs).toBe(2500);
    expect(byId.mapping.queryPreset.poll?.intervalMs).toBe(2500);
    expect(byId.setup.queryPreset.poll?.intervalMs).toBe(2000);
  });

  it("shares poll-while-active presets between route metadata and query hooks", () => {
    expect(POLL_WHILE_ACTIVE.jobsList).toEqual({ intervalMs: 4000, idleIntervalMs: 10_000 });
    expect(POLL_WHILE_ACTIVE.episodeJobs).toEqual({ intervalMs: 2500, idleIntervalMs: false });
    expect(byId.jobs.queryPreset.poll?.intervalMs).toBe(POLL_WHILE_ACTIVE.jobsList.intervalMs);
    expect(byId.jobs.queryPreset.poll?.idleIntervalMs).toBe(
      POLL_WHILE_ACTIVE.jobsList.idleIntervalMs,
    );
    expect(byId.episode.queryPreset.poll?.intervalMs).toBe(
      POLL_WHILE_ACTIVE.episodeJobs.intervalMs,
    );
    expect(byId.episode.queryPreset.poll?.idleIntervalMs).toBe(
      POLL_WHILE_ACTIVE.episodeJobs.idleIntervalMs,
    );
    expect(byId.jobs.queryPreset.poll?.condition).toMatch(/auto-appear/);
    expect(byId.episode.queryPreset.poll?.condition).toBe("queued or running jobs present");
  });

  it("resolves active/idle cadence and detects queued/running jobs", () => {
    expect(pollWhileActive(POLL_WHILE_ACTIVE.episodeJobs, true)).toBe(2500);
    expect(pollWhileActive(POLL_WHILE_ACTIVE.episodeJobs, false)).toBe(false);
    expect(pollWhileActive(POLL_WHILE_ACTIVE.jobsList, true)).toBe(4000);
    expect(pollWhileActive(POLL_WHILE_ACTIVE.jobsList, false)).toBe(10_000);
    expect(hasActiveJobs(undefined)).toBe(false);
    expect(hasActiveJobs([])).toBe(false);
    expect(hasActiveJobs([{ status: "succeeded" }, { status: "failed" }])).toBe(false);
    expect(hasActiveJobs([{ status: "queued" }])).toBe(true);
    expect(hasActiveJobs([{ status: "succeeded" }, { status: "running" }])).toBe(true);
  });
});

describe("widget slot composition", () => {
  const a11y: WidgetA11yContract = {
    headingLevel: 2,
    keyboard: [],
    motion: "none",
    liveRegion: "none",
  };

  it("filters gated slots and orders survivors without mutating declarations", () => {
    const slots: WidgetSlot<{ enabled: boolean }>[] = [
      { id: "late", label: "Late", order: 20, a11y },
      { id: "gated", label: "Gated", order: 15, when: (ctx) => ctx.enabled, a11y },
      { id: "early", label: "Early", order: 10, a11y },
    ];
    expect(resolveWidgetSlots(slots, { enabled: false }).map((slot) => slot.id)).toEqual([
      "early",
      "late",
    ]);
    expect(resolveWidgetSlots(slots, { enabled: true }).map((slot) => slot.id)).toEqual([
      "early",
      "gated",
      "late",
    ]);
    expect(slots.map((slot) => slot.id)).toEqual(["late", "gated", "early"]);
  });
});
