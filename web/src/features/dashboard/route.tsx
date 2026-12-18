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
  loader: () =>
    import("../../pages/DashboardPage").then((module) => ({ default: module.DashboardPage })),
  a11y: { focusOnMount: "heading" },
  failure: {
    escapeLabel: "Back to shows",
    escapeTo: "/shows",
  },
};
