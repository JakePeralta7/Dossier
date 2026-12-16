import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterAll, afterEach, beforeAll } from "vitest";
import { resetApiClientState } from "../api/client";
import { server } from "./server";

// jsdom has no layout engine; the review queue calls scrollIntoView after a
// keyboard move, so provide the no-op the browser would have.
if (!Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = () => {};
}

// jsdom cannot play media and logs "Not implemented" for play/pause; the
// review voice exhibit pauses its clip on unmount, so stub both methods.
HTMLMediaElement.prototype.play = () => Promise.resolve();
HTMLMediaElement.prototype.pause = () => {};

// index.html declares the language; mirror it for axe's page-level rules.
document.documentElement.lang = "en";

// jsdom has no canvas; axe probes it for color-contrast and handles a null
// context as "incomplete" instead of a violation. Silences jsdom's warning.
HTMLCanvasElement.prototype.getContext = (() =>
  null) as typeof HTMLCanvasElement.prototype.getContext;

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));
afterEach(() => {
  cleanup();
  server.resetHandlers();
  resetApiClientState();
  window.localStorage.clear();
});

afterAll(() => server.close());
