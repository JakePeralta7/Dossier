import { Cog } from "lucide-react";
import type { RouteFeature } from "../../core/registry";

export const settingsRoute: RouteFeature = {
  id: "settings",
  path: "/settings",
  shell: "app",
  nav: {
    section: "settings",
    label: "Settings",
    icon: Cog,
    order: 50,
    paletteParent: "Settings",
  },
  loader: () =>
    import("../../pages/SettingsPage").then((module) => ({ default: module.SettingsPage })),
  a11y: { focusOnMount: "heading" },
};
