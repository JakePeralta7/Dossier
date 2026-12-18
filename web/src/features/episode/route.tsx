import type { RouteFeature } from "../../core/registry";

export const episodeRoute: RouteFeature = {
  id: "episode",
  path: "/episodes/:id",
  shell: "app",
  navSection: "shows",
  loader: () =>
    import("../../pages/EpisodePage").then((module) => ({ default: module.EpisodePage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
