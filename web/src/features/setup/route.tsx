import type { RouteFeature } from "../../core/registry";

/**
 * Standalone first-run setup surface. It renders outside the app shell (the
 * shell has nothing to show before setup completes) and owns the `setup.write`
 * capability that used to be declared on the Settings route.
 */
export const setupRoute: RouteFeature = {
  id: "setup",
  path: "/setup",
  shell: "none",
  capabilities: ["setup.write"],
  loader: () => import("../../pages/SetupPage").then((module) => ({ default: module.SetupPage })),
  queryPreset: {
    id: "setup-first-run",
    keyRoots: ["setup"],
    poll: {
      intervalMs: 2000,
      target: "setup.status",
      condition: "model artifacts downloading",
    },
    overrides: [{ query: "setup.status", retry: false }],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "polite",
  },
};
