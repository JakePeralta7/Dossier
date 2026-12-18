import type { RouteFeature } from "../../core/registry";

export const editorRoute: RouteFeature = {
  id: "editor",
  path: "/episodes/:id/editor",
  shell: "none",
  navSection: "shows",
  loader: () => import("./EditorPage").then((module) => ({ default: module.EditorPage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    message: "This page could not finish loading. Try again, or go back to the episode.",
    escapeLabel: "Back to episode",
    escapeTo: "/episodes/:id",
  },
};
