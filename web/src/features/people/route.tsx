import type { RouteFeature } from "../../core/registry";

export const peopleRoute: RouteFeature = {
  id: "people",
  path: "/shows/:id/people",
  shell: "app",
  navSection: "shows",
  loader: () => import("../../pages/PeoplePage").then((module) => ({ default: module.PeoplePage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
