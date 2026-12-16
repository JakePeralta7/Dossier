import { fileURLToPath } from "node:url";
import { expect, type Locator, type Page, test } from "@playwright/test";

/**
 * 320px responsive verification (T74-DO): primary pages must not scroll
 * horizontally at 320px, the DataTable-backed Models view must reflow to
 * cards, and primary actions must meet the ui-components touch target
 * (--size-control-touch, 2.75rem = 44px). API responses are mocked via
 * page.route; axe runs page-level on touched views (320 project only).
 * Routes carry the app's `/ui/` base prefix.
 */

const SHOW_ID = "22222222-2222-4222-8222-222222222222";
const SHOW2_ID = "99999999-9999-4999-8999-999999999999";
const EPISODE_ID = "11111111-1111-4111-8111-111111111111";
const PERSON_ID = "33333333-3333-4333-8333-333333333333";
const PERSON2_ID = "66666666-6666-4666-8666-666666666666";
const SEASON_ID = "55555555-5555-4555-8555-555555555555";
const TS = "2026-01-01T00:00:00Z";

const show = {
  id: SHOW_ID,
  name: "Late Night",
  language: "en",
  created_at: TS,
  updated_at: TS,
  people: [],
};
const show2 = { ...show, id: SHOW2_ID, name: "Workshop" };
const season = {
  id: SEASON_ID,
  show_id: SHOW_ID,
  name: "Season 1",
  episode_count: 1,
  created_at: TS,
  updated_at: TS,
};
const source = {
  id: "source-mic",
  kind: "mic",
  key: "host",
  path: "audio/host.wav",
  role: "",
  stream_index: null,
  sha256: "source-sha",
  width: null,
  height: null,
  fps: null,
  sample_rate: 48000,
  channels: 1,
};
const episode = {
  id: EPISODE_ID,
  show_id: SHOW_ID,
  show_name: "Late Night",
  season_id: SEASON_ID,
  season_name: "Season 1",
  title: "Pilot",
  source_hash: null,
  duration_s: 600,
  status: "ready",
  created_at: TS,
  updated_at: TS,
  already_existed: false,
  sources: [source],
};
const person = {
  id: PERSON_ID,
  show_id: SHOW_ID,
  name: "Moran",
  role: "host",
  aliases: [],
  mics: [],
  consent: {},
  created_at: TS,
  updated_at: TS,
};
const person2 = { ...person, id: PERSON2_ID, name: "Guest", role: "guest" };
const personDetail = { ...person, voiceprints: [], faceprints: [], seats: [] };
const personStats = {
  person_id: PERSON_ID,
  person_name: "Moran",
  speaking_s: 600,
  speaking_share_pct: 60,
  turn_count: 12,
  mean_turn_s: 50,
  median_turn_s: 40,
  words: 900,
  words_per_minute: 150,
  segment_s: 360,
  longest_monologue_s: 120,
  screen_s: 600,
  screen_pct_runtime: 100,
  speaking_visible_s: 600,
  speaking_visible_share_pct: 100,
  interruptions: 2,
  interruption_attempts: 10,
  successful_interruption_rate: 0.2,
  backchannels: 3,
  appearances_speaking: 1,
  appearances_visible: 1,
  cleared: true,
  clearance_missing: [],
  clusters_total: 1,
  clusters_cleared: 1,
  audit: null,
};
const coverage = {
  segments_total: 10,
  segments_attributed: 10,
  segments_attributed_pct: 100,
  segment_duration_s: 360,
  segment_duration_attributed_s: 360,
  segment_duration_attributed_pct: 100,
  turns_total: 12,
  turns_attributed: 12,
  turns_attributed_pct: 100,
  unattributed_s: 0,
  unattributed_segment_s: 0,
  asd_available: false,
  asd_scored_share_pct: 0,
  asd_chunked_entries: 0,
  asd_legacy_entries: 0,
  asd_frame_s: 0,
  unassigned_face_clusters: 0,
  transcript_available: true,
  mean_speaker_confidence: 0.5,
};
const episodeStats = {
  episode_id: EPISODE_ID,
  show_id: SHOW_ID,
  season_id: SEASON_ID,
  runtime_s: 600,
  cast_size: 1,
  total_speaking_s: 600,
  speech_s: 600,
  overlapped_s: 0,
  overlapped_pct_runtime: 0,
  silence_s: 0,
  silence_ratio: 0,
  pairwise: [
    {
      person_id: PERSON_ID,
      person_name: "Moran",
      other_person_id: PERSON2_ID,
      other_person_name: "Guest",
      overlap_s: 12,
      events: 3,
    },
  ],
  median_response_latency_s: null,
  response_latency_count: 0,
  longest_pause_s: 0,
  persons: [personStats],
  coverage,
};
const rollupStats = {
  scope: "show",
  show_id: SHOW_ID,
  season_id: null,
  episode_count: 1,
  runtime_s: 600,
  cast_sizes: [1],
  cast_size_mean: 1,
  total_speaking_s: 600,
  speech_s: 600,
  overlapped_s: 0,
  overlapped_pct_runtime: 0,
  silence_s: 0,
  silence_ratio: 0,
  pairwise: [],
  median_response_latency_s: null,
  response_latency_count: 0,
  longest_pause_s: 0,
  audit_flag_episodes: 0,
  persons: [{ ...personStats, cleared: null }],
  coverage,
};
function makeJob(overrides: Record<string, unknown> = {}) {
  return {
    id: "job-1",
    episode_id: EPISODE_ID,
    kind: "analyze_episode",
    status: "running",
    progress: 0.4,
    message: "",
    params: {},
    created_at: TS,
    started_at: TS,
    finished_at: null,
    ...overrides,
  };
}
const jobs = [
  makeJob(),
  makeJob({ id: "job-2", kind: "diarize_episode", status: "queued", progress: 0 }),
  makeJob({
    id: "job-3",
    kind: "export_episode",
    status: "failed",
    progress: 0.2,
    message: "Export exploded",
  }),
];
const models = [
  {
    id: "77777777-7777-4777-8777-777777777777",
    kind: "voice",
    name: "voice-base",
    version: "1",
    path: "voice/v1",
    dim: 192,
    normalized: true,
    metrics: {
      der: { available: true, der: 0.12 },
      identification: { available: true, precision: 0.8, recall: 0.82, f1: 0.81 },
      asd: { available: false },
      worst_failure: "worst: late diarization",
    },
    created_at: TS,
  },
  {
    id: "88888888-8888-4888-8888-888888888888",
    kind: "face",
    name: "face-base",
    version: "2",
    path: "face/v2",
    dim: 512,
    normalized: true,
    metrics: {},
    created_at: TS,
  },
];
const setupStatus = {
  setup_complete: true,
  s3_configured: true,
  s3_endpoint_url: "https://s3.example.test:9000",
  s3_bucket: "media-bucket",
  s3_region: "us-east-1",
  s3_addressing_style: "path",
  access_key_present: true,
  secret_key_present: true,
  models_state: "complete",
  models_total: 19,
  models_done: 19,
  models_current: null,
  models_error_code: null,
};
const operatorSettings = {
  asr_backend: "faster-whisper",
  asr_language: null,
  diarizer_backend: "sherpa-diarizer",
  face_backend: "yunet-detector",
  face_embed_backend: "sface-embed",
  voice_backend: "eres2net-voice",
  asd_backend: "light-asd",
  include_asd: true,
  vad_backend: "energy-vad",
  voice_floor: 0.65,
  voice_margin: 0.06,
  face_floor: 0.8,
  face_margin: 0.1,
  voice_asnorm: true,
  voice_qmf_k: 0.25,
  asd_aggregation: "mean",
  asd_smoothing_frames: 3,
  asd_competition: true,
  asd_tracked_crops: false,
  voice_window_s: 4,
  voice_min_window_s: 1.5,
  voice_max_windows: 24,
  upload_max_bytes: 12345,
  upload_max_files: 7,
  queue_names: "cpu,gpu:0",
  models_dir: "/data/models",
};

const settingsView = {
  revision: 3,
  etag: '"settings-3"',
  updated_at: TS,
  updated_by: "local",
  sections: [
    {
      id: "storage",
      label: "Storage",
      description: "Object storage, model artifacts and data directories.",
      groups: [
        {
          id: "s3",
          label: "S3 object storage",
          description: "Endpoint, bucket and credentials.",
          fields: [
            {
              key: "s3_endpoint_url",
              label: "S3 endpoint URL",
              description: "HTTP(S) endpoint of the S3-compatible object store.",
              type: "string",
              secret: false,
              restart_required: false,
              restart_processes: [],
            },
            {
              key: "s3_access_key",
              label: "S3 access key",
              description: "Write-only S3 access key.",
              type: "secret",
              secret: true,
              restart_required: false,
              restart_processes: [],
              configured: true,
            },
            {
              key: "models_dir",
              label: "Models directory",
              description: "Root directory for model artifacts.",
              type: "path",
              secret: false,
              restart_required: true,
              restart_processes: ["worker"],
            },
          ],
        },
      ],
    },
  ],
  values: {
    s3_endpoint_url: "https://s3.example.test:9000",
    s3_access_key_configured: true,
    models_dir: "/data/models",
  },
  bootstrap: [
    { key: "database", label: "PostgreSQL", value: "postgres:5432/dossier", configured: true },
  ],
  s3_access_key_configured: true,
  s3_secret_key_configured: false,
  oidc_client_secret_configured: false,
  secret_errors: {},
};

function pageOf(items: unknown[]) {
  return { items, total: items.length, limit: 100, offset: 0 };
}

async function mockApi(page: Page) {
  await page.route(/.*/, async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    const method = route.request().method();
    const isApi = path.startsWith("/api/") || path === "/setup/status" || path === "/readyz";
    if (!isApi) return route.continue();
    const json = (body: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });
    if (path === "/setup/status") {
      // 404 from /setup/status is how a completed setup signals itself.
      return json({ code: "HTTPError", detail: "Not Found" }, 404);
    }
    if (path === "/api/auth/session") {
      return json({
        auth_enabled: false,
        authenticated: false,
        user: null,
        csrf_token: null,
      });
    }
    if (path === "/readyz") {
      return json({ status: "ok", checks: { database: "ok", valkey: "ok" } });
    }
    if (/\/media\//.test(path) || /\/thumb/.test(path)) {
      return route.fulfill({ status: 404, body: "" });
    }
    if (path === "/api/shows") return json(pageOf([show, show2]));
    if (/^\/api\/shows\/[^/]+\/episodes$/.test(path)) return json(pageOf([episode]));
    if (/^\/api\/shows\/[^/]+\/seasons\/[^/]+\/stats$/.test(path)) {
      return json({ ...rollupStats, scope: "season", season_id: SEASON_ID });
    }
    if (/^\/api\/shows\/[^/]+\/seasons$/.test(path)) return json([season]);
    if (/^\/api\/shows\/[^/]+\/stats$/.test(path)) return json(rollupStats);
    if (/^\/api\/shows\/[^/]+\/resources/.test(path)) return json(pageOf([]));
    if (/^\/api\/shows\/[^/]+$/.test(path)) return json(show);
    if (/^\/api\/people\/[^/]+\/voiceprints$/.test(path)) return json([]);
    if (/^\/api\/people\/[^/]+$/.test(path)) return json(personDetail);
    if (path === "/api/people") return json(pageOf([person, person2]));
    if (/^\/api\/episodes\/[^/]+\/stats$/.test(path)) return json(episodeStats);
    if (/^\/api\/episodes\/[^/]+\/matches\/suggestions$/.test(path)) {
      return json({
        episode_id: EPISODE_ID,
        match_floor: 0.5,
        match_margin: 0.1,
        threshold_source: "test",
        face_match_floor: 0.6,
        face_match_margin: 0.1,
        face_threshold_source: "test",
        clusters: [],
        skipped: [],
      });
    }
    if (/^\/api\/episodes\/[^/]+\/matches\/carryover-preview$/.test(path)) {
      return json({ episode_id: EPISODE_ID, template_episode_id: null, rows: [] });
    }
    if (/^\/api\/episodes\/[^/]+\/matches$/.test(path)) return json([]);
    if (/^\/api\/episodes\/[^/]+\/face-clusters\/seed-proposals$/.test(path)) {
      return json({ episode_id: EPISODE_ID, proposals: [] });
    }
    if (/^\/api\/episodes\/[^/]+\/face-clusters$/.test(path)) {
      return json({ clusters: [], suggestions: [], conflicts: [], excluded_track_ids: [] });
    }
    if (/^\/api\/episodes\//.test(path)) {
      const paged =
        path.endsWith("/tracks") ||
        path.endsWith("/turns") ||
        path.endsWith("/speaker-audit") ||
        path.endsWith("/unattributed-turns");
      if (paged) return json(pageOf([]));
      if (/^\/api\/episodes\/[^/]+$/.test(path)) return json(episode);
      return json(method === "GET" ? pageOf([]) : {});
    }
    if (path === "/api/jobs") return json(pageOf(jobs));
    if (/^\/api\/training\/runs\/[^/]+$/.test(path)) return json(models[0]);
    if (path === "/api/training/runs") return json(pageOf(models));
    if (path === "/api/settings") return json(settingsView);
    if (path === "/api/settings/s3") return json(setupStatus);
    if (path === "/api/settings/operator") return json(operatorSettings);
    if (path === "/api/settings/test-s3") return json({ ok: true, error_code: null });
    if (path === "/api/settings/download-models") return json(setupStatus);
    return json(method === "GET" ? pageOf([]) : {});
  });
}

async function expectNoPageHorizontalScroll(page: Page) {
  const metrics = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(
    metrics.scrollWidth,
    `scrollWidth ${metrics.scrollWidth} <= innerWidth ${metrics.innerWidth}`,
  ).toBeLessThanOrEqual(metrics.innerWidth);
}

async function expectMinHeight44(locator: Locator, label: string) {
  const box = await locator.boundingBox();
  expect(box, `${label} has a bounding box`).not.toBeNull();
  expect(box?.height ?? 0, `${label} height ${box?.height}`).toBeGreaterThanOrEqual(44);
}

const axePath = fileURLToPath(new URL("../node_modules/axe-core/axe.min.js", import.meta.url));
interface AxeViolation {
  id: string;
  impact: string | null;
  nodes: unknown[];
}
async function expectNoSeriousAxe(page: Page) {
  await page.addScriptTag({ path: axePath });
  const violations = await page.evaluate(async () => {
    const axe = (
      window as Window & {
        axe?: { run: (ctx: Document, opts: object) => Promise<{ violations: AxeViolation[] }> };
      }
    ).axe;
    if (!axe) throw new Error("axe not injected");
    const result = await axe.run(document, { resultTypes: ["violations"] });
    return result.violations
      .filter((v) => v.impact === "serious" || v.impact === "critical")
      .map((v) => ({ id: v.id, impact: v.impact, nodes: v.nodes.length }));
  });
  expect(violations, JSON.stringify(violations)).toEqual([]);
}

async function shot(page: Page, name: string) {
  await page.screenshot({ path: `test-results/320/${name}.png`, fullPage: true });
}

test.beforeEach(async ({ page }) => {
  await mockApi(page);
});

test("dashboard: no h-scroll at 320, recent episodes reachable", async ({ page }, testInfo) => {
  await page.goto("/ui/");
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByText("Recent episodes")).toBeVisible();
  await expect(page.getByRole("link", { name: /Pilot/ }).first()).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") await shot(page, "dashboard-320");
});

test("login: auth-enabled sign-in screen fits 320 and meets touch target", async ({
  page,
}, testInfo) => {
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        auth_enabled: true,
        authenticated: false,
        user: null,
        csrf_token: null,
      }),
    }),
  );
  await page.goto("/ui/shows");
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  const link = page.getByRole("link", { name: "Continue with single sign-on" });
  await expect(link).toBeVisible();
  await expect(link).toHaveAttribute("href", "/api/auth/oidc/login?next=%2Fshows");
  await expectMinHeight44(link, "Continue with single sign-on");
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") {
    await shot(page, "login-320");
    await expectNoSeriousAxe(page);
  }
});

test("shows: grid stacks at 320, New show meets touch target", async ({ page }, testInfo) => {
  await page.goto("/ui/shows");
  await expect(page.getByRole("heading", { name: "Shows" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Late Night/ })).toBeVisible();
  await expectMinHeight44(page.getByRole("button", { name: "New show" }).first(), "New show");
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") {
    await shot(page, "shows-320");
    await expectNoSeriousAxe(page);
  }
});

test("show detail: episode rows reachable, no h-scroll at 320", async ({ page }, testInfo) => {
  await page.goto(`/ui/shows/${SHOW_ID}`);
  await expect(page.getByRole("heading", { name: "Late Night" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Pilot/ })).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") await shot(page, "show-320");
});

test("people: roster rows reachable, no h-scroll at 320", async ({ page }, testInfo) => {
  await page.goto(`/ui/shows/${SHOW_ID}/people`);
  await expect(page.getByRole("heading", { name: "People" })).toBeVisible();
  await expect(page.getByText("Moran").first()).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") await shot(page, "people-320");
});

test("episode: stats cards at 320, table at desktop, no h-scroll", async ({ page }, testInfo) => {
  const is320 = testInfo.project.name === "chromium-mobile-320";
  await page.goto(`/ui/episodes/${EPISODE_ID}`);
  await expect(page.getByRole("heading", { name: "Pilot" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Statistics" })).toBeVisible();
  if (is320) {
    await expect(page.locator("table")).toBeHidden();
    await expect(page.locator("li").filter({ hasText: "Moran" }).first()).toBeVisible();
    await expect(page.getByText("Speaking").first()).toBeVisible();
  } else {
    await expect(page.locator("table")).toBeVisible();
  }
  await expectNoPageHorizontalScroll(page);
  if (is320) await shot(page, "episode-320");
});

test("mapping: review shell renders stacked, no h-scroll at 320", async ({ page }, testInfo) => {
  await page.goto(`/ui/episodes/${EPISODE_ID}/mapping`);
  await expect(page.getByRole("heading", { name: "Identity review" })).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") await shot(page, "mapping-320");
});

test("jobs: filters, toggle and Cancel meet touch target, no h-scroll", async ({
  page,
}, testInfo) => {
  await page.goto("/ui/jobs");
  await expect(page.getByRole("heading", { name: "Jobs" })).toBeVisible();
  await expectMinHeight44(page.getByRole("button", { name: "Running" }), "Running filter");
  await expectMinHeight44(
    page.getByRole("button", { name: /created/ }).first(),
    "Job expand toggle",
  );
  await expectMinHeight44(page.getByRole("button", { name: /Cancel/ }).first(), "Cancel job");
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") {
    await shot(page, "jobs-320");
    await expectNoSeriousAxe(page);
  }
});

test("models: cards at 320, table at desktop, keyboard expands", async ({ page }, testInfo) => {
  const is320 = testInfo.project.name === "chromium-mobile-320";
  await page.goto("/ui/models");
  await expect(page.getByRole("heading", { name: "Models" }).first()).toBeVisible();
  await expectMinHeight44(page.getByRole("button", { name: "New run" }).first(), "New run");
  if (is320) {
    await expect(page.locator("table")).toBeHidden();
    const toggle = page.getByRole("button", { name: /voice-base/ }).first();
    await expect(toggle).toBeVisible();
    await expectMinHeight44(toggle, "Model card toggle");
    await toggle.focus();
    await expect(toggle).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(
      page
        .locator("li")
        .filter({ hasText: "voice-base" })
        .getByText(/Artifact models/),
    ).toBeVisible();
    await shot(page, "models-320");
  } else {
    await expect(page.locator("table")).toBeVisible();
  }
  await expectNoPageHorizontalScroll(page);
  if (is320) await expectNoSeriousAxe(page);
});

test("settings: configured view renders, no h-scroll at 320", async ({ page }, testInfo) => {
  await page.goto("/ui/settings");
  await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
  await expect(page.getByRole("heading", { level: 2, name: "Storage" })).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") {
    await shot(page, "settings-320");
    await expectNoSeriousAxe(page);
  }
});

test("setup: standalone first-run page fits 320", async ({ page }, testInfo) => {
  await page.route("**/setup/status", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        setup_complete: false,
        s3_configured: false,
        s3_endpoint_url: null,
        s3_bucket: null,
        s3_region: null,
        s3_addressing_style: null,
        access_key_present: false,
        secret_key_present: false,
        models_state: "not_started",
        models_total: 0,
        models_done: 0,
        models_current: null,
        models_error_code: null,
      }),
    }),
  );
  await page.goto("/ui/setup");
  await expect(page.getByRole("heading", { level: 1, name: "First-run setup" })).toBeVisible();
  await expect(page.getByRole("heading", { level: 2, name: "S3 object storage" })).toBeVisible();
  await expect(page.getByLabel("Setup token")).toBeVisible();
  await expectNoPageHorizontalScroll(page);
  if (testInfo.project.name === "chromium-mobile-320") {
    await shot(page, "setup-320");
    await expectNoSeriousAxe(page);
  }
});
