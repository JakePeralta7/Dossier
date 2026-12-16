import { dashboardRoute } from "../features/dashboard/route";
import { editorRoute } from "../features/editor/route";
import { episodeRoute } from "../features/episode/route";
import { jobsRoute } from "../features/jobs/route";
import { mappingRoute } from "../features/mapping/route";
import { modelsRoute } from "../features/models/route";
import { peopleRoute } from "../features/people/route";
import { settingsRoute } from "../features/settings/route";
import { setupRoute } from "../features/setup/route";
import { showRoute } from "../features/show/route";
import { showsRoute } from "../features/shows/route";
import type { RouteFeature } from "./registry";

/**
 * The ONE static route composition root for the web app. Descriptors carry
 * metadata plus lazy loaders only — no descriptor imports a page module
 * statically. The array is ordered by the Task 9 lazy-split payoff order
 * (Models, Jobs, Dashboard, Shows, People, ShowPage, EpisodePage, Mapping,
 * Settings, then the pre-existing lazy Editor route); routing/shell behavior
 * derives from metadata, never from this array order.
 */
export const routeFeatures: readonly RouteFeature[] = [
  modelsRoute,
  jobsRoute,
  dashboardRoute,
  showsRoute,
  peopleRoute,
  showRoute,
  episodeRoute,
  mappingRoute,
  setupRoute,
  settingsRoute,
  editorRoute,
];
