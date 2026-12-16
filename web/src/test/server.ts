import { HttpResponse, http } from "msw";
import { setupServer } from "msw/node";
import { vi } from "vitest";

/**
 * Shared MSW server. Tests register handlers with `server.use(...)`; the setup
 * file fails a test that reaches an unhandled request, so no test can quietly
 * hit the real network. The default session probe reports auth disabled so
 * every existing suite keeps rendering the app exactly as before.
 */
export const server = setupServer(
  http.get("/api/auth/session", () =>
    HttpResponse.json({
      auth_enabled: false,
      authenticated: false,
      user: null,
      csrf_token: null,
    }),
  ),
);
/**
 * jsdom's FormData is rejected by Node's fetch when a test uploads a file
 * through the episode upload endpoint. Wrap fetch so a FormData body for
 * that endpoint is serialized to a real multipart payload (which the MSW
 * handler then parses normally) and everything else delegates unchanged.
 */
export function useFetchFormDataSerializer() {
  const originalFetch = globalThis.fetch;
  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const body = init?.body;
    if (body && typeof body === "object" && "entries" in body && url.includes("/episodes/upload")) {
      const form = body as FormData;
      const boundary = "----dossier-test-boundary";
      const chunks: string[] = [];
      for (const [name, value] of form.entries()) {
        chunks.push(`--${boundary}\r\n`);
        if (typeof value === "string") {
          chunks.push(`Content-Disposition: form-data; name="${name}"\r\n\r\n${value}\r\n`);
        } else {
          chunks.push(
            `Content-Disposition: form-data; name="${name}"; filename="${value.name}"\r\n` +
              `Content-Type: ${value.type || "application/octet-stream"}\r\n\r\n${await value.text()}\r\n`,
          );
        }
      }
      chunks.push(`--${boundary}--\r\n`);
      const headers = new Headers(init?.headers);
      headers.set("Content-Type", `multipart/form-data; boundary=${boundary}`);
      return originalFetch(input, {
        ...init,
        body: new TextEncoder().encode(chunks.join("")),
        headers: Object.fromEntries(headers.entries()),
      });
    }
    return originalFetch(input, init);
  });
}
