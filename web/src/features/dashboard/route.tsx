import { LayoutDashboard } from "lucide-react";
import type { RouteFeature } from "../../core/registry";

export const dashboardRoute: RouteFeature = {
  id: "dashboard",
  path: "/",
  shell: "app",
  nav: {
    section: "dashboard",
    label: "Dashboard",
    icon: LayoutDashboard,
    order: 10,
  },
  capabilities: ["dashboard.read", "health.read"],
  loader: () =>
    import("../../pages/DashboardPage").then((module) => ({ default: module.DashboardPage })),
  queryPreset: {
    id: "dashboard-summary",
    keyRoots: ["dashboard", "readyz"],
    overrides: [{ query: "readyz", retry: false }],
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
