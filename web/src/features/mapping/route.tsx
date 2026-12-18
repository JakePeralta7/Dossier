import type { RouteFeature } from "../../core/registry";

export const mappingRoute: RouteFeature = {
  id: "mapping",
  path: "/episodes/:id/mapping",
  shell: "app",
  navSection: "shows",
  loader: () =>
    import("../../pages/MappingPage").then((module) => ({ default: module.MappingPage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    escapeLabel: "Back to episode",
    escapeTo: "/episodes/:id",
  },
};
