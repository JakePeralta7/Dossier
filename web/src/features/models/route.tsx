import { Boxes } from "lucide-react";
import type { RouteFeature } from "../../core/registry";

export const modelsRoute: RouteFeature = {
  id: "models",
  path: "/models",
  shell: "app",
  nav: {
    section: "models",
    label: "Models",
    icon: Boxes,
    order: 40,
    paletteParent: "Models",
  },
  capabilities: ["models.read", "models.train"],
  loader: () => import("../../pages/ModelsPage").then((module) => ({ default: module.ModelsPage })),
  queryPreset: {
    id: "models-runs",
    keyRoots: ["models"],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: ["model-card-disclosure"],
    motion: "none",
    liveRegion: "polite",
  },
};
