import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { OperatorSettings, SetupStatus } from "../api/types";
import { resolveWidgetSlots } from "../core/registry";
import { expectNoSeriousAxeViolations } from "../test/axe";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { ModelArtifacts } from "./ModelArtifacts";
import { OPERATOR_SECTIONS, SettingsPage } from "./SettingsPage";
import { SetupWizard } from "./SetupWizard";

function makeStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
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

function serveSettings({
  status = makeStatus(),
  operator = makeOperator(),
  operatorFails = false,
  downloadedStatus,
}: {
  status?: SetupStatus;
  operator?: OperatorSettings;
  operatorFails?: boolean;
  downloadedStatus?: SetupStatus;
} = {}) {
  server.use(
    // 404 from /setup/status is how a completed setup signals itself.
    http.get("/setup/status", () =>
      HttpResponse.json({ code: "HTTPError", detail: "Not Found" }, { status: 404 }),
    ),
    http.get("/api/settings/s3", () => HttpResponse.json(status)),
    http.get("/api/settings/operator", () =>
      operatorFails
        ? HttpResponse.json({ code: "HTTPError", detail: "operator unavailable" }, { status: 503 })
        : HttpResponse.json(operator),
    ),
    http.post("/api/settings/download-models", () =>
      HttpResponse.json(downloadedStatus ?? makeStatus()),
    ),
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

describe("SettingsPage operator facts", () => {
  // Only the S3 card + bucket-count logic is pinned here; the per-field
  // operator inventory (headings, backend strings, threshold echoes) is
  // render trivia. The deleted-row absence asserts stay as regression
  // guards against the removed fields/path creeping back.
  it("renders the S3 card with a complete bucket count and no download button", async () => {
    serveSettings();
    renderSettings();

    expect(await screen.findByText("Object storage (S3)")).toBeVisible();
    expect(await screen.findByText("media-bucket")).toBeVisible();
    // Complete model state is unchanged: count shown, no download button.
    expect(screen.getByText("19 artifacts in bucket")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download models" })).not.toBeInTheDocument();

    // Deleted rows must stay deleted (cleanup-regression guards).
    expect(screen.queryByText("0.25")).not.toBeInTheDocument();
    expect(screen.queryByText("/data/models")).not.toBeInTheDocument();
    expect(screen.queryByText("Models directory")).not.toBeInTheDocument();
    expect(screen.queryByText("Voice AS-norm")).not.toBeInTheDocument();
    expect(screen.queryByText("Voice QMF k")).not.toBeInTheDocument();
  });

  it("shows partial bucket state with counts and the download button", async () => {
    const user = userEvent.setup();
    serveSettings({
      status: makeStatus({ models_state: "partial", models_total: 19, models_done: 3 }),
    });
    renderSettings();

    expect(await screen.findByText("3 of 19 artifacts in bucket")).toBeVisible();
    expect(
      screen.queryByText("No model artifacts detected in the bucket yet."),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Download models" }));

    expect(await screen.findByText("19 artifacts in bucket")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download models" })).not.toBeInTheDocument();
  });

  it("does not fetch operator facts when the initial setup load fails", async () => {
    let operatorCalls = 0;
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({ code: "HTTPError", detail: "status exploded" }, { status: 500 }),
      ),
      http.get("/api/settings/operator", () => {
        operatorCalls += 1;
        return HttpResponse.json(makeOperator());
      }),
    );
    renderSettings();

    expect(await screen.findByText("status exploded")).toBeVisible();
    expect(screen.getByText("Object storage (S3)")).toBeVisible();
    // No second, stacked alert from an operator fetch on a failed load.
    expect(operatorCalls).toBe(0);
    expect(screen.queryByText("Language & speech")).not.toBeInTheDocument();
    expect(screen.getAllByRole("alert")).toHaveLength(1);
  });

  it("renders operator sections in declared slot order from the pure row builders", async () => {
    serveSettings();
    renderSettings();

    expect(await screen.findByText("Language & speech")).toBeVisible();
    const slots = resolveWidgetSlots(OPERATOR_SECTIONS, makeOperator());
    expect(slots.map((slot) => slot.id)).toEqual(["language", "thresholds", "backends", "limits"]);
    expect(slots.map((slot) => slot.label)).toEqual([
      "Language & speech",
      "Matching thresholds",
      "Backends",
      "Limits & queues",
    ]);
    for (const slot of slots) {
      expect(slot.a11y.headingLevel).toBe(2);
      expect(slot.a11y.keyboard).toEqual([]);
      expect(slot.a11y.motion).toBe("none");
      expect(slot.a11y.liveRegion).toBe("none");
    }
    // Every section's rows come from its existing pure row builder.
    expect(screen.getByText("faster-whisper")).toBeVisible();
    expect(screen.getByText("0.65")).toBeVisible();
    expect(screen.getByText("yunet-detector")).toBeVisible();
    expect(screen.getByText("cpu,gpu:0")).toBeVisible();
    expect(screen.queryByText("Voice AS-norm")).not.toBeInTheDocument();

    const headings = slots.map((slot) =>
      screen.getByRole("heading", { level: 2, name: slot.label }),
    );
    for (let index = 1; index < headings.length; index += 1) {
      expect(
        headings[index - 1]?.compareDocumentPosition(headings[index] as Node) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
    }
  });

  it("keeps the S3 card when the operator facts fail to load", async () => {
    serveSettings({ operatorFails: true });
    renderSettings();

    expect(await screen.findByText("Object storage (S3)")).toBeVisible();
    expect(await screen.findByText("media-bucket")).toBeVisible();
    expect(await screen.findByText("operator unavailable")).toBeVisible();
    expect(screen.queryByText("Language & speech")).not.toBeInTheDocument();
    expect(screen.queryByText("Matching thresholds")).not.toBeInTheDocument();
  });
});

function makeIncompleteStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
  return makeStatus({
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
    ...overrides,
  });
}

interface CapturedSetupPost {
  tokenHeader: string | null;
  body: Record<string, unknown> | null;
}

function serveSetup(
  {
    testS3,
    complete,
    captured,
  }: {
    testS3?: () => Response;
    complete?: () => Response;
    captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost };
  } = { captured: {} },
) {
  server.use(
    http.get("/setup/status", () => HttpResponse.json(makeIncompleteStatus())),
    http.post("/setup/test-s3", async ({ request }) => {
      captured.test = {
        tokenHeader: request.headers.get("x-setup-token"),
        body: (await request.clone().json()) as Record<string, unknown>,
      };
      return testS3 ? testS3() : HttpResponse.json({ ok: true, error_code: null });
    }),
    http.post("/setup/complete", async ({ request }) => {
      captured.complete = {
        tokenHeader: request.headers.get("x-setup-token"),
        body: (await request.clone().json()) as Record<string, unknown>,
      };
      return complete ? complete() : HttpResponse.json({ ...makeStatus(), ok: true });
    }),
  );
}

async function fillSetupForm(
  user: ReturnType<typeof userEvent.setup>,
  { token = "setup-token-value" }: { token?: string } = {},
) {
  await user.type(screen.getByLabelText("Endpoint URL"), "https://s3.example.test:9000");
  await user.type(screen.getByLabelText("Bucket"), "media-bucket");
  await user.type(screen.getByLabelText("Access key"), "test-access-key");
  await user.type(screen.getByLabelText("Secret key"), "test-secret-key");
  await user.type(screen.getByLabelText("Setup token"), token);
}

describe("SettingsPage first-run setup", () => {
  it("renders the embedded setup section under the Settings heading", async () => {
    serveSetup();
    renderSettings();

    // Await the wizard-only step heading first (the loading state renders the
    // same "Settings" h1, so awaiting the h1 alone can race the swap).
    expect(
      await screen.findByRole("heading", { level: 2, name: "S3 object storage" }),
    ).toBeVisible();
    // Host page supplies the only h1; the embedded shell and step are h2s.
    expect(screen.getByRole("heading", { level: 1, name: "Settings" })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 2, name: "First-run setup" })).toBeVisible();
    expect(screen.getByLabelText("Setup token")).toBeVisible();
    expect(screen.queryByText("Object storage (S3)")).not.toBeInTheDocument();
  });

  it("tests the S3 connection with the setup token in the X-Setup-Token header", async () => {
    const user = userEvent.setup();
    const captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost } = {};
    serveSetup({ captured });
    renderSettings();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await fillSetupForm(user);

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    expect(
      await screen.findByText("Connection succeeded: the bucket answered a read-only check."),
    ).toBeVisible();
    expect(captured.test?.tokenHeader).toBe("setup-token-value");
    expect(captured.test?.body).toMatchObject({
      s3_endpoint_url: "https://s3.example.test:9000",
      s3_bucket: "media-bucket",
      s3_access_key: "test-access-key",
    });
  });

  it("surfaces a rejected setup token in the error summary, inline, and with focus", async () => {
    const user = userEvent.setup();
    const captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost } = {};
    serveSetup({
      captured,
      testS3: () =>
        HttpResponse.json({ code: "HTTPError", detail: "invalid setup token" }, { status: 403 }),
    });
    renderSettings();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await fillSetupForm(user, { token: "wrong-token" });

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    const message =
      "That setup token isn't valid. Check the API logs (docker compose logs api) for this boot's setup_token= line and try again — if too many attempts invalidated it, restart the API to mint a new one.";
    expect(captured.test?.tokenHeader).toBe("wrong-token");
    expect(await screen.findByText("Please fix the following problem")).toBeVisible();
    // Summary item and the inline field error both carry the message.
    expect(screen.getAllByText(message)).toHaveLength(2);
    expect(document.title).toBe("Error: First-run setup");
    // Focus moved to the summary on the empty-to-non-empty transition.
    const summary = screen.getByText("Please fix the following problem").closest("div");
    expect(document.activeElement).toBe(summary);
    expect(screen.getByLabelText("Setup token")).toHaveAttribute("aria-invalid", "true");

    // The summary link focuses the token field.
    await user.click(screen.getByRole("link", { name: message }));
    expect(document.activeElement).toBe(screen.getByLabelText("Setup token"));
  });

  it("completes setup against the token-gated endpoint and shows the completion panel", async () => {
    const user = userEvent.setup();
    const captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost } = {};
    serveSetup({ captured });
    renderSettings();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await fillSetupForm(user);

    await user.click(screen.getByRole("button", { name: "Complete setup" }));

    expect(
      await screen.findByRole("heading", { level: 2, name: "Object storage is configured" }),
    ).toBeVisible();
    expect(captured.complete?.tokenHeader).toBe("setup-token-value");
    expect(captured.complete?.body).toMatchObject({
      s3_endpoint_url: "https://s3.example.test:9000",
      s3_bucket: "media-bucket",
    });
    // Masked summary: configured facts shown, credential values never rendered.
    expect(screen.getByText("https://s3.example.test:9000")).toBeVisible();
    expect(screen.getAllByText("••••••••")).toHaveLength(2);
    expect(screen.queryByText("test-access-key")).not.toBeInTheDocument();
    expect(screen.queryByText("test-secret-key")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Dossier" })).toBeVisible();
    // Focus moved to the completion heading.
    expect(document.activeElement).toBe(
      screen.getByRole("heading", { level: 2, name: "Object storage is configured" }),
    );
  });
});

describe("Settings extracted wizard and model artifacts", () => {
  it("exposes SetupWizard and ModelArtifacts from their own modules", () => {
    expect(typeof SetupWizard).toBe("function");
    expect(typeof ModelArtifacts).toBe("function");
  });
});

describe("SettingsPage axe", () => {
  it("finds no serious or critical violations on operator settings", async () => {
    serveSettings();
    renderSettings();
    await screen.findByText("Language & speech");
    await expectNoSeriousAxeViolations(document.body);
  });

  it("finds no serious or critical violations in the first-run wizard", async () => {
    serveSetup();
    renderSettings();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await expectNoSeriousAxeViolations(document.body);
  });
});
