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
  capabilities: ["jobs.read", "jobs.cancel"],
  loader: () => import("../../pages/JobsPage").then((module) => ({ default: module.JobsPage })),
  queryPreset: {
    id: "jobs-list",
    keyRoots: ["jobs"],
    poll: { intervalMs: 4000, target: "jobs.list" },
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "none",
  },
};
