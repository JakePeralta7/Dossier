import { ListChecks } from "lucide-react";
import type { RouteFeature } from "../../core/registry";

export const jobsRoute: RouteFeature = {
  id: "jobs",
  path: "/jobs",
  shell: "app",
  nav: {
    section: "jobs",
    label: "Jobs",
    icon: ListChecks,
    order: 30,
    paletteParent: "Jobs",
  },
  loader: () => import("../../pages/JobsPage").then((module) => ({ default: module.JobsPage })),
  a11y: { focusOnMount: "heading" },
};
