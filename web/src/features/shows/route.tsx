import { Clapperboard } from "lucide-react";
import type { RouteFeature } from "../../core/registry";

export const showsRoute: RouteFeature = {
  id: "shows",
  path: "/shows",
  shell: "app",
  nav: {
    section: "shows",
    label: "Shows",
    icon: Clapperboard,
    order: 20,
    paletteParent: "Shows",
  },
  capabilities: ["shows.read", "shows.create"],
  loader: () => import("../../pages/ShowsPage").then((module) => ({ default: module.ShowsPage })),
  queryPreset: {
    id: "shows-list",
    keyRoots: ["shows"],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "none",
  },
};
