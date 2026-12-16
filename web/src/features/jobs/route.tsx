import { ListChecks } from "lucide-react";
import { POLL_WHILE_ACTIVE, type RouteFeature } from "../../core/registry";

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
    poll: {
      intervalMs: POLL_WHILE_ACTIVE.jobsList.intervalMs,
      idleIntervalMs: POLL_WHILE_ACTIVE.jobsList.idleIntervalMs,
      target: "jobs.list",
      condition:
        "queued or running jobs present; slow idle discovery tier keeps auto-appear prompt",
    },
  },
  a11y: {
    headingLevel: 1,
    focusOnMount: "heading",
    keyboard: [],
    motion: "none",
    liveRegion: "none",
  },
};
