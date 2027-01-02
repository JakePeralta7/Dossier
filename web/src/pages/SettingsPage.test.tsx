import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import {
  createMemoryRouter,
  Link,
  MemoryRouter,
  Outlet,
  Route,
  RouterProvider,
  Routes,
} from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OperatorSettings, SettingField, SettingsView, SetupStatus } from "../api/types";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { SettingsPage } from "./SettingsPage";

// --------------------------------------------------------------- fixtures

function field(key: string, overrides: Partial<SettingField> = {}): SettingField {
  return {
    key,
    label: overrides.label ?? key,
    description: overrides.description ?? `Help for ${key}.`,
    type: overrides.type ?? "string",
    secret: overrides.secret ?? false,
    restart_required: overrides.restart_required ?? false,
    restart_processes: overrides.restart_processes ?? [],
    ...overrides,
  } as SettingField;
}

const SECTIONS = [
  {
    id: "storage",
    label: "Storage",
    description: "Object storage, model artifacts and data directories.",
    anchor: "settings-storage",
    groups: [
      {
        id: "s3",
        label: "S3 object storage",
        description: "Endpoint, bucket and credentials.",
        anchor: "settings-storage-s3",
        advanced: false,
        fields: [
          field("s3_endpoint_url", { label: "S3 endpoint URL" }),
          field("s3_bucket", { label: "S3 bucket" }),
          field("s3_region", { label: "S3 region" }),
          field("s3_addressing_style", {
            label: "S3 addressing style",
            type: "enum",
            options: ["path", "virtual", "auto"],
          }),
          field("s3_access_key", { label: "S3 access key", type: "secret", secret: true }),
          field("s3_secret_key", { label: "S3 secret key", type: "secret", secret: true }),
        ],
      },
      {
        id: "paths",
        label: "Data and cache directories",
        description: "Root directories.",
        anchor: "settings-storage-paths",
        advanced: false,
        fields: [
          field("models_dir", {
            label: "Models directory",
            type: "path",
            restart_required: true,
            restart_processes: ["worker"],
          }),
        ],
      },
    ],
  },
  {
    id: "matching",
    label: "Matching and identity",
    description: "Thresholds.",
    anchor: "settings-matching",
    groups: [
      {
        id: "thresholds",
        label: "Decision thresholds",
        description: "Match floors and margins.",
        anchor: "settings-matching-thresholds",
        advanced: false,
        fields: [
          field("match_floor", { label: "Voice match floor", type: "number", min: 0, max: 1 }),
        ],
      },
      {
        id: "face",
        label: "Face detection and embedding",
        description: "Face sampling and geometry bounds.",
        anchor: "settings-matching-face",
        advanced: true,
        fields: [
          field("face_min_width", {
            label: "Face minimum width",
            type: "number",
            min: 0,
            max: 1,
            default: 0.03,
          }),
        ],
      },
    ],
  },
  {
    id: "authentication",
    label: "Authentication and access",
    description: "OIDC and cookie access.",
    anchor: "settings-authentication",
    groups: [
      {
        id: "oidc",
        label: "Single sign-on (OIDC)",
        description: "Optional OIDC gate.",
        anchor: "settings-authentication-oidc",
        advanced: false,
        fields: [field("oidc_enabled", { label: "OIDC enabled", type: "bool" })],
      },
      {
        id: "oidc_provider",
        label: "OIDC provider details",
        description: "Issuer, client and redirect values.",
        anchor: "settings-authentication-oidc_provider",
        advanced: false,
        visible_when: { oidc_enabled: "true" },
        fields: [
          field("oidc_issuer_url", { label: "OIDC issuer URL" }),
          field("oidc_client_id", { label: "OIDC client ID" }),
          field("oidc_client_secret", {
            label: "OIDC client secret",
            type: "secret",
            secret: true,
          }),
          field("oidc_redirect_uri", { label: "OIDC redirect URI" }),
          field("oidc_allowed_groups", { label: "OIDC allowed groups", type: "list" }),
        ],
      },
      {
        id: "access",
        label: "Session and host access",
        description: "Cookie flag.",
        anchor: "settings-authentication-access",
        advanced: false,
        fields: [field("cookie_secure", { label: "Secure cookies", type: "bool" })],
      },
    ],
  },
  {
    id: "jobs",
    label: "Jobs and editor",
    description: "Queue routing.",
    anchor: "settings-jobs",
    groups: [
      {
        id: "queues",
        label: "Queues, leases and websockets",
        description: "Queue names.",
        anchor: "settings-jobs-queues",
        advanced: false,
        fields: [
          field("queue_names", {
            label: "Queue names",
            restart_required: true,
            restart_processes: ["worker"],
          }),
          field("lock_ttl_ms", { label: "GPU lease TTL (ms)", type: "number", min: 0 }),
        ],
      },
    ],
  },
];

const DEFAULT_VALUES: Record<string, unknown> = {
  s3_endpoint_url: "https://s3.example.test:9000",
  s3_bucket: "media-bucket",
  s3_region: "us-east-1",
  s3_addressing_style: "path",
  s3_access_key_configured: true,
  s3_secret_key_configured: false,
  oidc_client_secret_configured: false,
  models_dir: "/data/models",
  match_floor: 0.65,
  face_min_width: 0.03,
  oidc_enabled: false,
  oidc_issuer_url: "",
  oidc_client_id: "",
  oidc_redirect_uri: "",
  oidc_allowed_groups: [],
  cookie_secure: false,
  queue_names: "cpu,gpu:0",
  lock_ttl_ms: 300000,
};

function makeView({ values, sections, ...rest }: Partial<SettingsView> = {}): SettingsView {
  return {
    revision: 7,
    etag: '"settings-7"',
    updated_at: "2026-12-16T10:00:00Z",
    updated_by: "local",
    sections: sections ?? SECTIONS,
    values: { ...DEFAULT_VALUES, ...values },
    s3_access_key_configured: true,
    s3_secret_key_configured: false,
    oidc_client_secret_configured: false,
    secret_errors: {},
    bootstrap: [
      { key: "database", label: "PostgreSQL", value: "postgres:5432/dossier", configured: true },
      { key: "settings_key", label: "Settings encryption key", value: null, configured: true },
    ],
    ...rest,
  };
}

function makeSetupStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
  return {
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
    ...overrides,
  };
}

function makeOperator(overrides: Partial<OperatorSettings> = {}): OperatorSettings {
  return {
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
    ...overrides,
  };
}

function serveSettings(view: SettingsView = makeView()) {
  server.use(
    http.get("/api/settings", () => HttpResponse.json(view)),
    http.get("/api/settings/s3", () => HttpResponse.json(makeSetupStatus())),
    http.get("/api/settings/operator", () => HttpResponse.json(makeOperator())),
  );
}

function renderSettings() {
  return render(
    <MemoryRouter initialEntries={["/settings"]}>
      <ReactRouterUiProvider>
        <SettingsPage />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

function renderSettingsWithNavigation() {
  return render(
    <MemoryRouter initialEntries={["/settings"]}>
      <ReactRouterUiProvider>
        <Link to="/episodes">Episodes</Link>
        <Routes>
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/episodes" element={<p>Episodes page</p>} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

interface PutCapture {
  revision?: number;
  values?: Record<string, unknown>;
}

function servePut(
  capture: PutCapture,
  respond: () => Response = () => HttpResponse.json(makeView({ revision: 8 })),
) {
  server.use(
    http.put("/api/settings", async ({ request }) => {
      const body = (await request.clone().json()) as {
        revision: number;
        values: Record<string, unknown>;
      };
      capture.revision = body.revision;
      capture.values = body.values;
      return respond();
    }),
  );
}

// ------------------------------------------------------------------ tests

describe("SettingsPage rendering", () => {
  it("renders every server group and its values with restart badges", async () => {
    serveSettings();
    renderSettings();

    expect(await screen.findByRole("heading", { level: 2, name: "Storage" })).toBeVisible();
    expect(screen.getByRole("heading", { level: 2, name: "Matching and identity" })).toBeVisible();
    expect(
      screen.getByRole("heading", { level: 2, name: "Authentication and access" }),
    ).toBeVisible();
    expect(screen.getByRole("heading", { level: 3, name: "S3 object storage" })).toBeVisible();
    expect(screen.getByRole("heading", { level: 3, name: "Single sign-on (OIDC)" })).toBeVisible();

    expect(screen.getByLabelText("S3 endpoint URL")).toHaveValue("https://s3.example.test:9000");
    expect(screen.getByLabelText("Voice match floor")).toHaveValue(0.65);
    // Advertised metadata min may come from an exclusive `gt` validator: the
    // UI must not turn it into an inclusive HTML bound.
    const leaseTtl = screen.getByLabelText("GPU lease TTL (ms)");
    expect(leaseTtl).not.toHaveAttribute("min");
    expect(leaseTtl).not.toHaveAttribute("max");
    expect(screen.getByLabelText("OIDC enabled")).not.toBeChecked();
    expect(screen.getByLabelText("Secure cookies")).not.toBeChecked();

    // Secrets render as state only - never a value.
    expect(screen.getByText("Configured")).toBeVisible();
    expect(screen.getAllByText("Not set").length).toBeGreaterThanOrEqual(1);
    expect(document.querySelector('input[value="stored-secret"]')).toBeNull();

    // Restart-required fields carry a visible badge.
    expect(screen.getAllByText("Restart required: worker")).toHaveLength(2);

    // Deployment facts are read-only and secret-free.
    expect(screen.getByRole("heading", { level: 2, name: "Deployment (read-only)" })).toBeVisible();
    expect(screen.getByText("postgres:5432/dossier")).toBeVisible();
    expect(screen.getByText("configured")).toBeVisible();
  });

  it("lists stored-secret decryption failures without leaking anything", async () => {
    serveSettings(
      makeView({
        secret_errors: { s3_secret_key: "settings_key_missing" },
      }),
    );
    renderSettings();

    expect(await screen.findByText(/stored value cannot be decrypted/i)).toBeVisible();
    expect(screen.getByText(/settings_key_missing/)).toBeVisible();
  });
});

describe("SettingsPage editing", () => {
  it("tracks dirty state, resets, and saves only changed values with the revision", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: PutCapture = {};
    servePut(capture);
    renderSettings();

    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");

    expect(screen.getByText(/Unsaved changes/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Save changes" })).toBeEnabled();

    await user.click(screen.getByRole("button", { name: "Discard" }));
    expect(input).toHaveValue(0.65);
    expect(screen.getByText(/No unsaved changes/)).toBeVisible();

    await user.clear(input);
    await user.type(input, "0.7");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Settings saved.")).toBeVisible();
    expect(capture.revision).toBe(7);
    expect(capture.values).toEqual({ match_floor: 0.7 });
  });

  it("sends a replacement secret and omits untouched secrets", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: PutCapture = {};
    servePut(capture);
    renderSettings();

    const secret = await screen.findByLabelText("S3 secret key");
    await user.type(secret, "replacement-secret");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(capture.values).toBeDefined());
    expect(capture.values).toEqual({ s3_secret_key: "replacement-secret" });
  });

  it("clears a configured secret explicitly and can undo", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: PutCapture = {};
    servePut(capture);
    renderSettings();

    await screen.findByLabelText("S3 access key");
    await user.click(screen.getAllByRole("button", { name: "Clear" })[0] as HTMLElement);
    expect(screen.getByText("Will be cleared")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Undo clear" }));
    expect(screen.queryByText("Will be cleared")).not.toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: "Clear" })[0] as HTMLElement);
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(capture.values).toBeDefined());
    expect(capture.values).toEqual({ s3_access_key: null });
  });

  it("never renders or submits the masked placeholder of a stored secret", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: PutCapture = {};
    servePut(capture);
    renderSettings();

    const secret = await screen.findByLabelText("S3 access key");
    expect(secret).toHaveValue("");
    await user.type(secret, "typed-value");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(capture.values).toBeDefined());
    expect(capture.values?.s3_access_key).toBe("typed-value");
    expect(JSON.stringify(capture.values)).not.toContain("••");
  });
});

describe("SettingsPage validation and conflicts", () => {
  it("maps 422 field errors into the summary, inline error and focus", async () => {
    const user = userEvent.setup();
    serveSettings();
    servePut({}, () =>
      HttpResponse.json(
        {
          type: "about:blank",
          title: "Unprocessable Content",
          status: 422,
          detail: "settings validation failed",
          code: "ValidationError",
          errors: [
            {
              field: "match_floor",
              code: "invalid",
              detail: "must be less than or equal to 1",
            },
          ],
        },
        { status: 422 },
      ),
    );
    renderSettings();

    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "2");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("There is a problem")).toBeVisible();
    expect(screen.getAllByText("Voice match floor: must be less than or equal to 1")).toHaveLength(
      2,
    );
    expect(document.title).toBe("Error: Settings");
    expect(input).toHaveAttribute("aria-invalid", "true");
    const summary = screen.getByText("There is a problem").closest("div");
    expect(document.activeElement).toBe(summary);

    await user.click(
      screen.getByRole("link", { name: "Voice match floor: must be less than or equal to 1" }),
    );
    expect(document.activeElement).toBe(input);
  });

  it("requires OIDC issuer, client and redirect before enabling it client-side", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: PutCapture = {};
    servePut(capture);
    renderSettings();

    await user.click(await screen.findByLabelText("OIDC enabled"));
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("There is a problem")).toBeVisible();
    expect(
      screen.getAllByText("OIDC issuer URL: required when OIDC is enabled").length,
    ).toBeGreaterThanOrEqual(1);
    expect(capture.values).toBeUndefined();
  });

  it("shows a reload path on a 409 revision conflict", async () => {
    const user = userEvent.setup();
    let gets = 0;
    const stale = makeView();
    const fresh = makeView({
      revision: 9,
      etag: '"settings-9"',
      values: { match_floor: 0.75 },
    });
    server.use(
      http.get("/api/settings", () => {
        gets += 1;
        return HttpResponse.json(gets === 1 ? stale : fresh);
      }),
      http.get("/api/settings/s3", () => HttpResponse.json(makeSetupStatus())),
      http.get("/api/settings/operator", () => HttpResponse.json(makeOperator())),
      http.put("/api/settings", () =>
        HttpResponse.json(
          { code: "settings_conflict", detail: "settings revision conflict" },
          { status: 409 },
        ),
      ),
    );
    renderSettings();

    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText(/revision conflict/i)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Reload settings" }));

    await waitFor(() => expect(screen.getByLabelText("Voice match floor")).toHaveValue(0.75));
    expect(screen.queryByText(/revision conflict/i)).not.toBeInTheDocument();
  });

  it("keeps the 409 conflict banner visible across field edits until reset", async () => {
    const user = userEvent.setup();
    const stale = makeView();
    server.use(
      http.get("/api/settings", () => HttpResponse.json(stale)),
      http.get("/api/settings/s3", () => HttpResponse.json(makeSetupStatus())),
      http.get("/api/settings/operator", () => HttpResponse.json(makeOperator())),
      http.put("/api/settings", () =>
        HttpResponse.json(
          { code: "settings_conflict", detail: "settings revision conflict" },
          { status: 409 },
        ),
      ),
    );
    renderSettings();

    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText(/revision conflict/i)).toBeVisible();

    // Editing a field must not hide the conflict banner.
    await user.type(input, "1");
    expect(screen.getByText(/revision conflict/i)).toBeVisible();

    // Discard/reset clears the conflict.
    await user.click(screen.getByRole("button", { name: "Discard" }));
    expect(screen.queryByText(/revision conflict/i)).not.toBeInTheDocument();
  });

  it("banners saved restart-required fields with their process", async () => {
    const user = userEvent.setup();
    serveSettings();
    const view = makeView();
    servePut({}, () =>
      HttpResponse.json({ ...view, revision: 8, restart_required: ["models_dir"] }),
    );
    renderSettings();

    const input = await screen.findByLabelText("Models directory");
    await user.clear(input);
    await user.type(input, "/srv/models");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText(/Restart worker to apply: Models directory/)).toBeVisible();
  });
});

describe("SettingsPage S3 draft test", () => {
  it("tests the draft values without persisting anything", async () => {
    const user = userEvent.setup();
    serveSettings();
    const capture: Record<string, unknown> = {};
    let puts = 0;
    server.use(
      http.post("/api/settings/test-s3", async ({ request }) => {
        Object.assign(capture, (await request.clone().json()) as Record<string, unknown>);
        return HttpResponse.json({ ok: true, error_code: null });
      }),
      http.put("/api/settings", () => {
        puts += 1;
        return HttpResponse.json(makeView({ revision: 8 }));
      }),
    );
    renderSettings();

    const endpoint = await screen.findByLabelText("S3 endpoint URL");
    await user.clear(endpoint);
    await user.type(endpoint, "https://draft.example.test:9000");
    await user.type(screen.getByLabelText("S3 access key"), "draft-access");
    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(
      await screen.findByText("Connection succeeded: the bucket answered a read-only check."),
    ).toBeVisible();
    expect(capture.s3_endpoint_url).toBe("https://draft.example.test:9000");
    expect(capture.s3_bucket).toBe("media-bucket");
    expect(capture.s3_access_key).toBe("draft-access");
    expect(capture.s3_secret_key).toBeUndefined();
    expect(puts).toBe(0);
  });

  it("reports a structured probe failure", async () => {
    const user = userEvent.setup();
    serveSettings();
    server.use(
      http.post("/api/settings/test-s3", () =>
        HttpResponse.json({ ok: false, error_code: "access_denied" }),
      ),
    );
    renderSettings();

    await screen.findByLabelText("S3 endpoint URL");
    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(await screen.findByText("The endpoint rejected the credentials.")).toBeVisible();
  });
});

describe("SettingsPage model artifacts", () => {
  it("preserves download retry for partial buckets", async () => {
    const user = userEvent.setup();
    serveSettings();
    server.use(
      http.get("/api/settings/s3", () =>
        HttpResponse.json(makeSetupStatus({ models_state: "partial", models_done: 3 })),
      ),
      http.post("/api/settings/download-models", () => HttpResponse.json(makeSetupStatus())),
    );
    renderSettings();

    expect(await screen.findByText("3 of 19 artifacts in bucket")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Download models" }));
    expect(await screen.findByText("19 artifacts in bucket")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download models" })).not.toBeInTheDocument();
  });
});

afterEach(() => {
  vi.unstubAllEnvs();
  window.location.hash = "";
  window.history.replaceState(null, "", "/");
});

describe("SettingsPage disclosure", () => {
  it("renders groups as disclosures with honest state", async () => {
    serveSettings();
    renderSettings();

    const basic = await screen.findByRole("button", { name: "S3 object storage" });
    expect(basic).toHaveAttribute("aria-expanded", "true");
    const panelId = basic.getAttribute("aria-controls");
    expect(panelId).toBe("settings-storage-s3-panel");
    expect(document.getElementById(panelId as string)).not.toHaveAttribute("hidden");

    // Advanced groups start collapsed but stay mounted, so drafts survive.
    expect(screen.getByRole("button", { name: "Face detection and embedding" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.getByLabelText("Face minimum width")).not.toBeVisible();

    // An inactive conditional group is collapsed with a note naming the mode.
    expect(screen.getByRole("button", { name: "OIDC provider details" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.getByText(/Used when OIDC enabled is on/)).toBeVisible();

    // Group headers carry secret state.
    expect(screen.getByText("1 of 2 secrets configured")).toBeVisible();
  });

  it("auto-opens a conditional group when its mode is enabled", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettings();

    await user.click(await screen.findByLabelText("OIDC enabled"));

    expect(screen.getByRole("button", { name: "OIDC provider details" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  });

  it("opens and scrolls to a group from a field hash deep link", async () => {
    const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
    window.location.hash = "#setting-face_min_width";
    serveSettings();
    renderSettings();

    expect(
      await screen.findByRole("button", { name: "Face detection and embedding" }),
    ).toHaveAttribute("aria-expanded", "true");
    expect(scroll).toHaveBeenCalledWith({ behavior: "smooth", block: "start" });
    scroll.mockRestore();
  });

  it("scrolls deep links instantly under prefers-reduced-motion", async () => {
    const original = window.matchMedia;
    window.matchMedia = vi.fn().mockReturnValue({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }) as typeof window.matchMedia;
    const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
    try {
      window.location.hash = "#settings-storage-s3";
      serveSettings();
      renderSettings();

      await screen.findByRole("button", { name: "S3 object storage" });
      expect(scroll).toHaveBeenCalledWith({ behavior: "auto", block: "start" });
    } finally {
      scroll.mockRestore();
      window.matchMedia = original;
    }
  });

  it("defers a deep-link scroll until a manually collapsed group is visible", async () => {
    const user = userEvent.setup();
    const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
    serveSettings();
    renderSettings();

    const toggle = await screen.findByRole("button", { name: "Face detection and embedding" });
    // Advanced groups start collapsed; record an explicit collapse.
    await user.click(toggle);
    await user.click(toggle);
    scroll.mockClear();

    window.location.hash = "#setting-face_min_width";
    await waitFor(() => expect(toggle).toHaveAttribute("aria-expanded", "false"));
    expect(scroll).not.toHaveBeenCalled();

    await user.click(toggle);
    await waitFor(() => expect(scroll).toHaveBeenCalled());
    scroll.mockRestore();
  });

  it("remembers a manual collapse and the error summary link reveals the erroring group", async () => {
    const user = userEvent.setup();
    serveSettings();
    servePut({}, () =>
      HttpResponse.json(
        {
          type: "about:blank",
          title: "Unprocessable Content",
          status: 422,
          detail: "settings validation failed",
          code: "ValidationError",
          errors: [
            {
              field: "face_min_width",
              code: "invalid",
              detail: "must be less than or equal to 1",
            },
          ],
        },
        { status: 422 },
      ),
    );
    renderSettings();

    const toggle = await screen.findByRole("button", { name: "Face detection and embedding" });
    await user.click(toggle);
    const input = screen.getByLabelText("Face minimum width");
    await user.clear(input);
    await user.type(input, "2");
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");

    await user.click(screen.getByRole("button", { name: "Save changes" }));

    // The manual choice wins over the automatic error reason...
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    // ...but the summary link still reveals the group and focuses the field.
    await user.click(await screen.findByRole("link", { name: /Face minimum width:/ }));
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await waitFor(() => expect(document.activeElement).toBe(input));
  });
});

describe("SettingsPage save scope and guards", () => {
  it("discards pending secret replace and clear intents with the page draft", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettings();

    const secret = await screen.findByLabelText("S3 secret key");
    await user.type(secret, "pending-secret");
    expect(screen.getByText(/Unsaved changes/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Discard" }));

    expect(secret).toHaveValue("");
    expect(screen.getByText(/No unsaved changes/)).toBeVisible();

    await user.click(screen.getAllByRole("button", { name: "Clear" })[0] as HTMLElement);
    expect(screen.getByText("Will be cleared")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Discard" }));
    expect(screen.queryByText("Will be cleared")).not.toBeInTheDocument();
  });

  it("drops saved secret variables from the mutation cache once settled", async () => {
    const user = userEvent.setup();
    serveSettings();
    servePut({});
    const { client } = renderSettings();

    await user.type(await screen.findByLabelText("S3 secret key"), "replacement-secret");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Settings saved.")).toBeVisible();
    await waitFor(() => expect(client.getMutationCache().getAll()).toHaveLength(0));
  });

  it("guards unload only while the draft is dirty", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettings();
    const input = await screen.findByLabelText("Voice match floor");

    const clean = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(clean);
    expect(clean.defaultPrevented).toBe(false);

    await user.clear(input);
    await user.type(input, "0.7");
    const dirty = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(dirty);
    expect(dirty.defaultPrevented).toBe(true);
  });

  it("holds a popstate departure while dirty and leaves only after confirmation", async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, "", "/settings");
    const settingsUrl = window.location.href;
    serveSettings();
    renderSettings();
    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");

    window.history.pushState(null, "", "/episodes");
    const pushState = vi.spyOn(window.history, "pushState");
    const back = vi.spyOn(window.history, "back").mockImplementation(() => {});
    try {
      window.dispatchEvent(new PopStateEvent("popstate"));

      expect(pushState).toHaveBeenCalledWith(null, "", settingsUrl);
      const dialog = await screen.findByRole("dialog");
      await user.click(within(dialog).getByRole("button", { name: "Discard changes" }));
      expect(back).toHaveBeenCalledTimes(1);

      // The confirming navigation's own popstate passes through suppressed.
      window.dispatchEvent(new PopStateEvent("popstate"));
      expect(pushState).toHaveBeenCalledTimes(1);
      expect(back).toHaveBeenCalledTimes(1);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    } finally {
      pushState.mockRestore();
      back.mockRestore();
    }
  });

  it("does not hold hash-only popstate while dirty", async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, "", "/settings#settings-jobs");
    serveSettings();
    renderSettings();
    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");

    window.history.pushState(null, "", "/settings#settings-storage-s3");
    const pushState = vi.spyOn(window.history, "pushState");
    window.dispatchEvent(new PopStateEvent("popstate"));

    expect(pushState).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    pushState.mockRestore();
  });

  it("holds the leave guard for pending secret replacements", async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, "", "/settings");
    serveSettings();
    renderSettings();
    await user.type(await screen.findByLabelText("S3 secret key"), "pending-secret");

    window.history.pushState(null, "", "/episodes");
    const pushState = vi.spyOn(window.history, "pushState");
    try {
      window.dispatchEvent(new PopStateEvent("popstate"));

      expect(pushState).toHaveBeenCalledTimes(1);
      expect(await screen.findByRole("dialog")).toBeVisible();
    } finally {
      pushState.mockRestore();
    }
  });

  it("holds an in-app link while dirty and navigates after confirmation", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettingsWithNavigation();
    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");

    await user.click(screen.getByRole("link", { name: "Episodes" }));
    const dialog = await screen.findByRole("dialog");
    expect(screen.queryByText("Episodes page")).not.toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Keep editing" }));
    expect(screen.queryByText("Episodes page")).not.toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: "Episodes" }));
    const again = await screen.findByRole("dialog");
    await user.click(within(again).getByRole("button", { name: "Discard changes" }));
    expect(await screen.findByText("Episodes page")).toBeVisible();
  });

  it("strips the router basename from a held link target", async () => {
    // The real app mounts BrowserRouter with basename="/ui/"; navigate() would
    // prepend it again if the guard kept the browser pathname as-is.
    vi.stubEnv("BASE_URL", "/ui/");
    const user = userEvent.setup();
    const router = createMemoryRouter(
      [
        {
          element: (
            <ReactRouterUiProvider>
              <Link to="/episodes?tab=1#top">Episodes</Link>
              <Outlet />
            </ReactRouterUiProvider>
          ),
          children: [
            { path: "/settings", element: <SettingsPage /> },
            { path: "/episodes", element: <p>Episodes page</p> },
          ],
        },
      ],
      { basename: "/ui", initialEntries: ["/ui/settings"] },
    );
    serveSettings();
    render(<RouterProvider router={router} />);

    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");
    await user.click(screen.getByRole("link", { name: "Episodes" }));
    const dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Discard changes" }));

    expect(await screen.findByText("Episodes page")).toBeVisible();
    // The router location keeps the basename, but it is prefixed exactly
    // once: "/ui/episodes", never the old broken "/ui/ui/episodes".
    expect(router.state.location.pathname).toBe("/ui/episodes");
    expect(router.state.location.search).toBe("?tab=1");
    expect(router.state.location.hash).toBe("#top");
  });

  it("requires confirmation before Discard all resets the page draft", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettings();
    const input = await screen.findByLabelText("Voice match floor");
    await user.clear(input);
    await user.type(input, "0.7");

    await user.click(screen.getByRole("button", { name: "Discard all" }));
    let dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(input).toHaveValue(0.7);

    await user.click(screen.getByRole("button", { name: "Discard all" }));
    dialog = await screen.findByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Discard all changes" }));
    expect(input).toHaveValue(0.65);
    expect(screen.getByText(/No unsaved changes/)).toBeVisible();
  });

  it("exposes the sticky save bar as a settings action group", async () => {
    serveSettings();
    renderSettings();

    const bar = await screen.findByRole("group", { name: "Settings actions" });
    expect(bar).toHaveClass("sticky");
    expect(screen.getByRole("button", { name: "Discard" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled();
  });

  it("offers a section jump on narrow viewports and updates the hash", async () => {
    const user = userEvent.setup();
    serveSettings();
    renderSettings();

    const select = await screen.findByLabelText("Jump to section");
    await user.selectOptions(select, "settings-jobs");

    expect(window.location.hash).toBe("#settings-jobs");
  });
});

describe("SettingsPage axe", () => {
  it("finds no serious or critical violations", async () => {
    serveSettings();
    renderSettings();
    await screen.findByRole("heading", { level: 2, name: "Storage" });
    await expectNoSeriousAxeViolations(document.body);
  });
});

describe("SettingsPage API access tokens", () => {
  it("lists tokens when OIDC is enabled", async () => {
    serveSettings(makeView({ values: { oidc_enabled: true } }));
    server.use(
      http.get("/api/auth/tokens", () =>
        HttpResponse.json({
          items: [
            {
              id: "0193f000-0000-7000-8000-000000000001",
              name: "laptop-cli",
              scopes: ["read"],
              created_at: "2026-12-20T10:00:00Z",
              updated_at: "2026-12-20T10:00:00Z",
              last_used_at: null,
              expires_at: "2027-03-20T10:00:00Z",
              revoked_at: null,
              age_days: 0,
              days_until_expiry: 90,
              rotation_due: false,
              rotation_reasons: [],
            },
          ],
          total: 1,
          limit: 50,
          offset: 0,
        }),
      ),
    );
    renderSettings();

    expect(await screen.findByText("API access tokens")).toBeInTheDocument();
    expect(await screen.findByText("laptop-cli")).toBeInTheDocument();
  });

  it("explains that tokens need OIDC when it is disabled", async () => {
    serveSettings();
    renderSettings();

    expect(await screen.findByText(/Enable OIDC authentication/i)).toBeInTheDocument();
    expect(screen.queryByLabelText("Token name")).not.toBeInTheDocument();
  });
});
