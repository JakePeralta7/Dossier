import { expectNoSeriousAxeViolations } from "@jakeperalta7/ui-components/test/axe";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { SetupStatus } from "../api/types";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { SetupPage } from "./SetupPage";

function makeStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
  return {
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
    ...overrides,
  };
}

function LocationProbe() {
  const { pathname } = useLocation();
  return <output data-testid="location">{pathname}</output>;
}

function renderSetup() {
  return render(
    <MemoryRouter initialEntries={["/setup"]}>
      <SetupPage />
      <LocationProbe />
    </MemoryRouter>,
  );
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
    http.get("/setup/status", () => HttpResponse.json(makeStatus())),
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
      return complete
        ? complete()
        : HttpResponse.json({
            ...makeStatus({
              setup_complete: true,
              s3_configured: true,
              s3_endpoint_url: "https://s3.example.test:9000",
              s3_bucket: "media-bucket",
              access_key_present: true,
              secret_key_present: true,
              models_state: "complete",
            }),
            ok: true,
          });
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

describe("SetupPage standalone first-run", () => {
  it("renders the wizard on the full-page shell with a single h1", async () => {
    serveSetup();
    renderSetup();

    expect(
      await screen.findByRole("heading", { level: 2, name: "S3 object storage" }),
    ).toBeVisible();
    expect(screen.getByRole("heading", { level: 1, name: "First-run setup" })).toBeVisible();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByLabelText("Setup token")).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Settings" })).not.toBeInTheDocument();
    expect(screen.getByTestId("location")).toHaveTextContent("/setup");
  });

  it("tests the S3 connection with the setup token in the X-Setup-Token header", async () => {
    const user = userEvent.setup();
    const captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost } = {};
    serveSetup({ captured });
    renderSetup();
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
    renderSetup();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await fillSetupForm(user, { token: "wrong-token" });

    await user.click(screen.getByRole("button", { name: "Test connection" }));

    const message =
      "That setup token isn't valid. Check the API logs (docker compose logs api) for this boot's setup_token= line and try again — if too many attempts invalidated it, restart the API to mint a new one.";
    expect(captured.test?.tokenHeader).toBe("wrong-token");
    expect(await screen.findByText("Please fix the following problem")).toBeVisible();
    expect(screen.getAllByText(message)).toHaveLength(2);
    expect(document.title).toBe("Error: First-run setup");
    const summary = screen.getByText("Please fix the following problem").closest("div");
    expect(document.activeElement).toBe(summary);
    expect(screen.getByLabelText("Setup token")).toHaveAttribute("aria-invalid", "true");

    await user.click(screen.getByRole("link", { name: message }));
    expect(document.activeElement).toBe(screen.getByLabelText("Setup token"));
  });

  it("completes setup against the token-gated endpoint and shows the completion panel", async () => {
    const user = userEvent.setup();
    const captured: { test?: CapturedSetupPost; complete?: CapturedSetupPost } = {};
    serveSetup({ captured });
    renderSetup();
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
    expect(screen.getByRole("heading", { level: 1, name: "Setup complete" })).toBeVisible();
    expect(screen.getByText("https://s3.example.test:9000")).toBeVisible();
    expect(screen.getAllByText("••••••••")).toHaveLength(2);
    expect(screen.queryByText("test-access-key")).not.toBeInTheDocument();
    expect(screen.queryByText("test-secret-key")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Dossier" })).toBeVisible();
    expect(document.activeElement).toBe(
      screen.getByRole("heading", { level: 2, name: "Object storage is configured" }),
    );
  });

  it("redirects to the dashboard once setup is complete", async () => {
    server.use(
      http.get("/setup/status", () => HttpResponse.json(makeStatus({ setup_complete: true }))),
    );
    renderSetup();

    expect(await screen.findByTestId("location")).toHaveTextContent("/");
  });

  it("redirects to the dashboard when the setup routes already locked out (404)", async () => {
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({ code: "HTTPError", detail: "Not Found" }, { status: 404 }),
      ),
    );
    renderSetup();

    expect(await screen.findByTestId("location")).toHaveTextContent("/");
  });

  it("shows a retryable error when the status cannot be loaded", async () => {
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({ code: "HTTPError", detail: "status exploded" }, { status: 500 }),
      ),
    );
    renderSetup();

    expect(await screen.findByRole("alert")).toHaveTextContent(/could not load setup status/i);
  });
});

describe("SetupPage axe", () => {
  it("finds no serious or critical violations", async () => {
    serveSetup();
    renderSetup();
    await screen.findByRole("heading", { level: 2, name: "S3 object storage" });
    await expectNoSeriousAxeViolations(document.body);
  });
});
