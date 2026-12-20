import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { ApiToken, ApiTokenCreated } from "../api/types";
import { renderWithQuery as render } from "../test/query";
import { server } from "../test/server";
import { ApiTokensCard } from "./ApiTokensCard";

const CREATED_AT = "2026-12-20T10:00:00Z";

function token(overrides: Partial<ApiToken> = {}): ApiToken {
  return {
    id: "0193f000-0000-7000-8000-000000000001",
    name: "laptop-cli",
    scopes: ["read"],
    created_at: CREATED_AT,
    updated_at: CREATED_AT,
    last_used_at: null,
    expires_at: "2027-03-20T10:00:00Z",
    revoked_at: null,
    age_days: 0,
    days_until_expiry: 90,
    rotation_due: false,
    rotation_reasons: [],
    ...overrides,
  };
}

function created(overrides: Partial<ApiTokenCreated> = {}): ApiTokenCreated {
  return { ...token(), token: "dos_plaintext-shown-once-0123456789", ...overrides };
}

function page(items: ApiToken[], total = items.length) {
  return { items, total, limit: 50, offset: 0 };
}

function serveList(items: ApiToken[], total = items.length) {
  server.use(http.get("/api/auth/tokens", () => HttpResponse.json(page(items, total))));
}

describe("ApiTokensCard", () => {
  it("explains that tokens need authentication and never fetches when disabled", () => {
    render(<ApiTokensCard authEnabled={false} />);
    expect(screen.getByText(/Enable OIDC authentication/i)).toBeInTheDocument();
    expect(screen.queryByLabelText("Token name")).not.toBeInTheDocument();
  });

  it("shows the empty state", async () => {
    serveList([]);
    render(<ApiTokensCard authEnabled />);
    expect(await screen.findByText("No API tokens yet.")).toBeInTheDocument();
  });

  it("creates a token, reveals the plaintext once and drops it on close", async () => {
    const user = userEvent.setup();
    let posted: Record<string, unknown> | null = null;
    const createdToken = created();
    server.use(
      http.get("/api/auth/tokens", () => HttpResponse.json(page([token()]))),
      http.post("/api/auth/tokens", async ({ request }) => {
        posted = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(createdToken, { status: 201 });
      }),
    );
    render(<ApiTokensCard authEnabled />);

    await user.type(screen.getByLabelText("Token name"), "laptop-cli");
    await user.selectOptions(screen.getByLabelText("Scopes"), "write");
    await user.clear(screen.getByLabelText("Expires in (days)"));
    await user.type(screen.getByLabelText("Expires in (days)"), "30");
    await user.click(screen.getByRole("button", { name: "Create token" }));

    await waitFor(() => expect(posted).not.toBeNull());
    const captured = posted as Record<string, unknown> | null;
    expect(captured).toMatchObject({ name: "laptop-cli", scopes: ["write"] });
    expect(typeof captured?.expires_at).toBe("string");

    expect(await screen.findByText(createdToken.token)).toBeInTheDocument();
    expect(screen.getByText(/cannot be retrieved again/i)).toBeInTheDocument();
    expect(window.localStorage.getItem(createdToken.token)).toBeNull();
    expect(JSON.stringify(window.sessionStorage)).not.toContain(createdToken.token);

    await user.click(screen.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByText(createdToken.token)).not.toBeInTheDocument());
  });

  it("rejects an out-of-range expiry before calling the API", async () => {
    const user = userEvent.setup();
    let called = false;
    server.use(
      http.get("/api/auth/tokens", () => HttpResponse.json(page([]))),
      http.post("/api/auth/tokens", () => {
        called = true;
        return HttpResponse.json(created(), { status: 201 });
      }),
    );
    render(<ApiTokensCard authEnabled />);

    await user.type(screen.getByLabelText("Token name"), "x");
    await user.clear(screen.getByLabelText("Expires in (days)"));
    await user.type(screen.getByLabelText("Expires in (days)"), "0");
    await user.click(screen.getByRole("button", { name: "Create token" }));

    expect(await screen.findByText(/between 1 and 365/i)).toBeInTheDocument();
    expect(called).toBe(false);
  });

  it("lists metadata and revokes after confirmation", async () => {
    const user = userEvent.setup();
    let deleted: string | null = null;
    server.use(
      http.get("/api/auth/tokens", () =>
        HttpResponse.json(page([token({ name: "ci-worker", scopes: ["read", "write"] })], 3)),
      ),
      http.delete("/api/auth/tokens/:tokenId", ({ params }) => {
        deleted = String(params.tokenId);
        return new HttpResponse(null, { status: 204 });
      }),
    );
    render(<ApiTokensCard authEnabled />);

    expect(await screen.findByText("ci-worker")).toBeInTheDocument();
    expect(screen.getByText("read, write")).toBeInTheDocument();
    expect(screen.getByText("Showing 1 of 3 tokens.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Revoke" }));
    expect(await screen.findByText(/stops working immediately/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Revoke token" }));

    await waitFor(() => expect(deleted).toBe(token().id));
  });

  it("drops the plaintext from the mutation cache when unmounted mid-reveal", async () => {
    const user = userEvent.setup();
    const createdToken = created();
    server.use(
      http.get("/api/auth/tokens", () => HttpResponse.json(page([]))),
      http.post("/api/auth/tokens", () => HttpResponse.json(createdToken, { status: 201 })),
    );
    const { client, unmount } = render(<ApiTokensCard authEnabled />);

    await user.type(screen.getByLabelText("Token name"), "laptop-cli");
    await user.click(screen.getByRole("button", { name: "Create token" }));
    expect(await screen.findByText(createdToken.token)).toBeInTheDocument();
    expect(client.getMutationCache().getAll()).toHaveLength(1);

    unmount();

    await waitFor(() => expect(client.getMutationCache().getAll()).toHaveLength(0));
  });

  it("surfaces a load failure", async () => {
    server.use(
      http.get("/api/auth/tokens", () =>
        HttpResponse.json(
          {
            type: "about:blank",
            title: "Internal Server Error",
            status: 500,
            detail: "internal server error",
            code: "InternalError",
          },
          { status: 500 },
        ),
      ),
    );
    render(<ApiTokensCard authEnabled />);
    expect(await screen.findByRole("alert")).toBeInTheDocument();
  });
});
