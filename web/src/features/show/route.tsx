import type { RouteFeature } from "../../core/registry";

export const showRoute: RouteFeature = {
  id: "show",
  path: "/shows/:id",
  shell: "app",
  navSection: "shows",
  loader: () => import("../../pages/ShowPage").then((module) => ({ default: module.ShowPage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
