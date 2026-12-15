import type { RouteFeature } from "../../core/registry";

export const showRoute: RouteFeature = {
  id: "show",
  path: "/shows/:id",
  shell: "app",
  navSection: "shows",
  capabilities: ["shows.read", "episodes.read", "shows.write"],
  loader: () => import("../../pages/ShowPage").then((module) => ({ default: module.ShowPage })),
  queryPreset: {
    id: "show-detail",
    keyRoots: ["shows", "episodes", "setup"],
    overrides: [{ query: "setup.operator", retry: false }],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: ["tabs", "wrapped-stepper"],
    motion: "respects-reduced-motion",
    liveRegion: "polite",
  },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
