import type { RouteFeature } from "../../core/registry";

/**
 * Standalone first-run setup surface. It renders outside the app shell (the
 * shell has nothing to show before setup completes).
 */
export const setupRoute: RouteFeature = {
  id: "setup",
  path: "/setup",
  shell: "none",
  loader: () => import("../../pages/SetupPage").then((module) => ({ default: module.SetupPage })),
  a11y: { focusOnMount: "heading" },
};
