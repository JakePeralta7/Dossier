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
  capabilities: ["settings.read", "setup.write"],
  loader: () =>
    import("../../pages/SettingsPage").then((module) => ({ default: module.SettingsPage })),
  queryPreset: {
    id: "settings-setup",
    keyRoots: ["setup"],
    poll: {
      intervalMs: 2000,
      target: "setup.status",
      condition: "model artifacts downloading",
    },
    overrides: [
      { query: "setup.status", retry: false },
      { query: "setup.s3", retry: false },
      { query: "setup.operator", retry: false },
    ],
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "polite",
  },
};
