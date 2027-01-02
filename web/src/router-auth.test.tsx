import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { HttpResponse, http } from "msw";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { sessionDisplayName } from "./AppShell";
import { api } from "./api/client";
import { loginHrefFor, validateNextPath } from "./components/LoginScreen";
import { AppRoutes } from "./router";
import { renderWithQuery as render } from "./test/query";
import { server } from "./test/server";

const COMPLETE_STATUS = {
  setup_complete: true,
  s3_configured: false,
  access_key_present: false,
  secret_key_present: false,
  models_state: "complete",
  models_total: 0,
  models_done: 0,
  models_current: null,
  models_error_code: null,
} as const;

const EMPTY_SHOWS = { items: [], total: 0, limit: 100, offset: 0 };

const AUTH_OFF = {
  auth_enabled: false,
  authenticated: false,
  user: null,
  csrf_token: null,
};

const AUTH_ON_UNAUTHENTICATED = {
  auth_enabled: true,
  authenticated: false,
  user: null,
  csrf_token: null,
};

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <ReactRouterUiProvider>
        <AppRoutes />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  vi.spyOn(api, "setupStatus").mockResolvedValue(COMPLETE_STATUS);
});

describe("login next-path validation", () => {
  it("keeps local paths and resets suspicious or auth paths", () => {
    expect(validateNextPath("/shows/abc?tab=people")).toBe("/shows/abc?tab=people");
    expect(validateNextPath("/")).toBe("/");
    expect(validateNextPath("//evil.example/path")).toBe("/");
    expect(validateNextPath("https://evil.example/path")).toBe("/");
    expect(validateNextPath("/login")).toBe("/");
    expect(validateNextPath("/login/reset")).toBe("/");
    expect(validateNextPath("/api/auth/oidc/login")).toBe("/");
    expect(validateNextPath("/shows\\evil")).toBe("/");
    expect(loginHrefFor("/shows/abc?tab=people")).toBe(
      "/api/auth/oidc/login?next=%2Fshows%2Fabc%3Ftab%3Dpeople",
    );
  });

  it("prefixes the SPA base path so the callback lands on a served route", () => {
    vi.stubEnv("BASE_URL", "/ui/");
    try {
      expect(loginHrefFor("/shows/abc?tab=people")).toBe(
        "/api/auth/oidc/login?next=%2Fui%2Fshows%2Fabc%3Ftab%3Dpeople",
      );
      expect(loginHrefFor("/")).toBe("/api/auth/oidc/login?next=%2Fui%2F");
      expect(loginHrefFor("//evil.example/path")).toBe("/api/auth/oidc/login?next=%2Fui%2F");
    } finally {
      vi.unstubAllEnvs();
    }
  });
});

describe("session display name", () => {
  it("prefers name, then preferred_username, then email, then a generic label", () => {
    expect(
      sessionDisplayName({
        name: "Ada Lovelace",
        preferred_username: "ada",
        email: "ada@example.test",
      }),
    ).toBe("Ada Lovelace");
    expect(
      sessionDisplayName({
        name: "  ",
        preferred_username: "ada",
        email: "ada@example.test",
      }),
    ).toBe("ada");
    expect(sessionDisplayName({ email: "ada@example.test" })).toBe("ada@example.test");
    expect(sessionDisplayName({})).toBe("Signed in");
    expect(sessionDisplayName(null)).toBe("Signed in");
  });
});

describe("auth-disabled mode", () => {
  it("renders the app unchanged with no login gate or identity chrome", async () => {
    let sessionProbes = 0;
    server.use(
      http.get("/api/auth/session", () => {
        sessionProbes += 1;
        return HttpResponse.json(AUTH_OFF);
      }),
      http.get("/api/shows", () => HttpResponse.json(EMPTY_SHOWS)),
    );

    renderAt("/shows");

    expect(await screen.findByRole("heading", { name: "Shows" })).toBeVisible();
    await waitFor(() => expect(sessionProbes).toBeGreaterThanOrEqual(1));
    expect(screen.queryByRole("heading", { name: "Sign in" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", { name: "Continue with single sign-on" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sign out" })).not.toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Main navigation" })).toBeVisible();
  });
});

describe("auth-enabled mode", () => {
  it("shows the login screen and does not fetch protected page data", async () => {
    let showRequests = 0;
    server.use(
      http.get("/api/auth/session", () => HttpResponse.json(AUTH_ON_UNAUTHENTICATED)),
      http.get("/api/shows", () => {
        showRequests += 1;
        return HttpResponse.json(EMPTY_SHOWS);
      }),
    );

    renderAt("/shows");

    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Continue with single sign-on" })).toBeVisible();
    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    // Give any mistakenly-mounted page query a chance to fire.
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 25);
    });
    expect(showRequests).toBe(0);
  });

  it("builds the SSO link with the encoded local next path and a 44px target", async () => {
    server.use(http.get("/api/auth/session", () => HttpResponse.json(AUTH_ON_UNAUTHENTICATED)));

    renderAt("/shows/abc?tab=people&q=1");

    const link = await screen.findByRole("link", { name: "Continue with single sign-on" });
    expect(link).toHaveAttribute(
      "href",
      "/api/auth/oidc/login?next=%2Fshows%2Fabc%3Ftab%3Dpeople%26q%3D1",
    );
    expect(link).toHaveClass("touch-target");
  });

  it("shows generic error copy when the URL carries auth_error", async () => {
    server.use(http.get("/api/auth/session", () => HttpResponse.json(AUTH_ON_UNAUTHENTICATED)));

    renderAt("/shows?auth_error=1");

    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    expect(await screen.findByRole("alert")).toHaveTextContent(/could not be completed/i);
  });

  it("renders the app with identity; logout sends CSRF and returns to login", async () => {
    const user = userEvent.setup();
    let sessionCalls = 0;
    let logoutCalls = 0;
    let logoutHeader: string | null = null;
    server.use(
      http.get("/api/auth/session", () => {
        sessionCalls += 1;
        if (sessionCalls === 1) {
          return HttpResponse.json({
            auth_enabled: true,
            authenticated: true,
            user: {
              email: "ada@example.test",
              name: "Ada Lovelace",
              preferred_username: "ada",
            },
            csrf_token: "csrf-123",
          });
        }
        return HttpResponse.json(AUTH_ON_UNAUTHENTICATED);
      }),
      http.get("/api/shows", () => HttpResponse.json(EMPTY_SHOWS)),
      http.post("/api/auth/logout", ({ request }) => {
        logoutCalls += 1;
        logoutHeader = request.headers.get("x-csrf-token");
        return new HttpResponse(null, { status: 204 });
      }),
    );

    renderAt("/shows");

    expect(await screen.findByRole("heading", { name: "Shows" })).toBeVisible();
    expect(await screen.findByText("Ada Lovelace")).toBeVisible();
    const signOut = screen.getByRole("button", { name: "Sign out" });
    expect(signOut).toBeVisible();

    await user.click(signOut);

    await waitFor(() => expect(logoutCalls).toBe(1));
    expect(logoutHeader).toBe("csrf-123");
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    await waitFor(() => expect(sessionCalls).toBeGreaterThanOrEqual(2));
    expect(screen.queryByRole("heading", { name: "Shows" })).not.toBeInTheDocument();
  });

  it("shows actionable feedback when logout fails and keeps the session", async () => {
    const user = userEvent.setup();
    let logoutCalls = 0;
    server.use(
      http.get("/api/auth/session", () =>
        HttpResponse.json({
          auth_enabled: true,
          authenticated: true,
          user: {
            email: "ada@example.test",
            name: "Ada Lovelace",
            preferred_username: "ada",
          },
          csrf_token: "csrf-123",
        }),
      ),
      http.get("/api/shows", () => HttpResponse.json(EMPTY_SHOWS)),
      http.post("/api/auth/logout", () => {
        logoutCalls += 1;
        return HttpResponse.json({ code: "internal_error", detail: "boom" }, { status: 500 });
      }),
    );

    renderAt("/shows");

    expect(await screen.findByRole("heading", { name: "Shows" })).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Sign out" }));

    await waitFor(() => expect(logoutCalls).toBe(1));
    expect(await screen.findByText(/could not sign out/i)).toBeVisible();
    expect(screen.getByRole("heading", { name: "Shows" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Sign in" })).not.toBeInTheDocument();
  });

  it("lets setup incomplete win over login and keeps the wizard reachable", async () => {
    vi.mocked(api.setupStatus).mockRestore();
    server.use(
      http.get("/setup/status", () =>
        HttpResponse.json({
          setup_complete: false,
          s3_configured: false,
          access_key_present: false,
          secret_key_present: false,
          models_state: "not_started",
          models_total: 0,
          models_done: 0,
          models_current: null,
          models_error_code: null,
        }),
      ),
      http.get("/api/auth/session", () => HttpResponse.json(AUTH_ON_UNAUTHENTICATED)),
      http.get("/api/shows", () => HttpResponse.json(EMPTY_SHOWS)),
    );

    renderAt("/shows");

    expect(
      await screen.findByRole("heading", { level: 2, name: "S3 object storage" }),
    ).toBeVisible();
    expect(screen.getByRole("heading", { level: 1, name: "First-run setup" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Sign in" })).not.toBeInTheDocument();
  });

  it("re-probes the session on a 401 and lands on login", async () => {
    let sessionCalls = 0;
    server.use(
      http.get("/api/auth/session", () => {
        sessionCalls += 1;
        if (sessionCalls === 1) {
          return HttpResponse.json({
            auth_enabled: true,
            authenticated: true,
            user: { name: "Ada Lovelace", preferred_username: "ada", email: null },
            csrf_token: "csrf-123",
          });
        }
        return HttpResponse.json(AUTH_ON_UNAUTHENTICATED);
      }),
      http.get("/api/shows", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );

    renderAt("/shows");

    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    await waitFor(() => expect(sessionCalls).toBeGreaterThanOrEqual(2));
    expect(screen.queryByRole("heading", { name: "Shows" })).not.toBeInTheDocument();
  });

  it("re-probes again after an authenticated recovery following a 401", async () => {
    let sessionCalls = 0;
    server.use(
      http.get("/api/auth/session", () => {
        sessionCalls += 1;
        // 1: mount 1 authenticated, 2: post-401 probe -> unauthenticated,
        // 3: mount 2 recovered (re-login) -> authenticated, 4: post-401 probe -> unauthenticated
        if (sessionCalls === 1 || sessionCalls === 3) {
          return HttpResponse.json({
            auth_enabled: true,
            authenticated: true,
            user: { name: "Ada Lovelace", preferred_username: "ada", email: null },
            csrf_token: "csrf-123",
          });
        }
        return HttpResponse.json(AUTH_ON_UNAUTHENTICATED);
      }),
      http.get("/api/shows", () =>
        HttpResponse.json(
          { code: "auth_required", detail: "authentication required" },
          { status: 401 },
        ),
      ),
    );

    const first = renderAt("/shows");
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    await waitFor(() => expect(sessionCalls).toBeGreaterThanOrEqual(2));
    first.unmount();

    // Fresh mount simulates a new navigation after re-login: session is
    // authenticated again, then a 401 must trigger another re-probe (latch
    // was reset on authenticated recovery, not stuck from mount 1).
    renderAt("/shows");
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeVisible();
    await waitFor(() => expect(sessionCalls).toBeGreaterThanOrEqual(4));
  });
});
