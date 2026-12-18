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
  loader: () => import("../../pages/ShowsPage").then((module) => ({ default: module.ShowsPage })),
  a11y: { focusOnMount: "heading" },
};
