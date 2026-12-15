import type { RouteFeature } from "../../core/registry";

export const episodeRoute: RouteFeature = {
  id: "episode",
  path: "/episodes/:id",
  shell: "app",
  navSection: "shows",
  capabilities: ["episodes.read", "episodes.write", "episodes.analyze"],
  loader: () =>
    import("../../pages/EpisodePage").then((module) => ({ default: module.EpisodePage })),
  queryPreset: {
    id: "episode-workspace",
    keyRoots: ["episodes", "shows"],
    poll: { intervalMs: 2500, target: "episodes.jobs" },
    overrides: [{ query: "episodes.transcript", retry: false }],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: ["wrapped-stepper"],
    motion: "respects-reduced-motion",
    liveRegion: "polite",
  },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
