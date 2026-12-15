import type { RouteFeature } from "../../core/registry";

export const peopleRoute: RouteFeature = {
  id: "people",
  path: "/shows/:id/people",
  shell: "app",
  navSection: "shows",
  capabilities: ["people.read", "people.write"],
  loader: () => import("../../pages/PeoplePage").then((module) => ({ default: module.PeoplePage })),
  queryPreset: {
    id: "show-people",
    keyRoots: ["shows", "people"],
    overrides: [{ query: "people.detail", retry: false }],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "polite",
  },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
