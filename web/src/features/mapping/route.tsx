import type { RouteFeature } from "../../core/registry";

export const mappingRoute: RouteFeature = {
  id: "mapping",
  path: "/episodes/:id/mapping",
  shell: "app",
  navSection: "shows",
  capabilities: ["review.read", "review.write", "review.export"],
  loader: () =>
    import("../../pages/MappingPage").then((module) => ({ default: module.MappingPage })),
  queryPreset: {
    id: "identity-review",
    keyRoots: ["episodes", "shows", "people"],
    poll: { intervalMs: 2500, target: "episodes.jobs" },
    overrides: [
      { query: "episodes.identitySuggestions", retry: false },
      { query: "episodes.faceClusters", retry: false },
      { query: "episodes.seedProposals", retry: false },
      { query: "episodes.carryoverPreview", retry: false },
      { query: "people.voiceprints", retry: false },
    ],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: ["review-shortcuts"],
    motion: "none",
    liveRegion: "polite",
  },
  failure: {
    escapeLabel: "Back to episode",
    escapeTo: "/episodes/:id",
  },
};
