import type { RouteFeature } from "../../core/registry";

export const editorRoute: RouteFeature = {
  id: "editor",
  path: "/episodes/:id/editor",
  shell: "none",
  navSection: "shows",
  capabilities: ["editor.session", "editor.jobs"],
  loader: () => import("./EditorPage").then((module) => ({ default: module.EditorPage })),
  queryPreset: {
    id: "editor-session",
    keyRoots: [],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "polite",
  },
  failure: {
    message: "This page could not finish loading. Try again, or go back to the episode.",
    escapeLabel: "Back to episode",
    escapeTo: "/episodes/:id",
  },
};
