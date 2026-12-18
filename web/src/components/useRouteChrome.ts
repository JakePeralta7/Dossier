import { useEffect, useRef } from "react";
import { useLocation } from "react-router-dom";
import type { RouteFocusOnMount } from "../core/registry";

const APP_NAME = "Dossier";

function mainHeading(): HTMLElement | null {
  return (
    document.querySelector<HTMLElement>("main h1") ?? document.querySelector<HTMLElement>("h1")
  );
}

/**
 * Keep `document.title` and keyboard focus in step with client-side routing.
 * The title always follows the page heading. After a route change, focus moves
 * according to the route's declared policy: `"heading"` focuses the page `h1`
 * so the next Tab starts from the new page, `"self"` focuses the `main`
 * landmark, and `"none"` leaves focus alone. The first mount only sets the
 * title: stealing focus on load would fight the browser's own focus and break
 * tests that render a route deep in the tree. A missing target is a no-op.
 *
 * Lazy routes render a Suspense fallback without an h1 before their page chunk
 * resolves, so when no heading is present when the effect runs, watch for the
 * route's h1 to appear and then apply the title and (on navigation) focus it.
 *
 * The heading text can change after the route renders (data loading), so the
 * title follows the heading instead of being frozen at navigation time.
 */
export function useRouteChrome(focusOnMount: RouteFocusOnMount = "heading"): void {
  const { pathname } = useLocation();
  // Track the path rather than a first-run boolean: StrictMode runs effects
  // twice on mount and a boolean would make the second run steal focus.
  const previousPath = useRef(pathname);

  useEffect(() => {
    // A policy change alone must not steal focus; only a path change can.
    const navigated = previousPath.current !== pathname;
    const focusHeading = navigated && focusOnMount === "heading";
    previousPath.current = pathname;
    let heading: HTMLElement | null = null;
    let headingObserver: MutationObserver | null = null;
    let rootObserver: MutationObserver | null = null;

    const applyTitle = () => {
      const title = heading?.textContent?.trim();
      document.title = title ? `${title} · ${APP_NAME}` : APP_NAME;
    };

    const observeHeading = (next: HTMLElement) => {
      heading = next;
      applyTitle();
      if (focusHeading) {
        heading.tabIndex = -1;
        heading.focus();
      }
      headingObserver = new MutationObserver(applyTitle);
      headingObserver.observe(heading, {
        childList: true,
        characterData: true,
        subtree: true,
      });
    };

    if (navigated && focusOnMount === "self") {
      const main = document.querySelector<HTMLElement>("main");
      if (main) {
        main.tabIndex = -1;
        main.focus();
      }
    }

    const initial = mainHeading();
    if (initial) {
      observeHeading(initial);
    } else {
      applyTitle();
      rootObserver = new MutationObserver(() => {
        const next = mainHeading();
        if (!next) return;
        rootObserver?.disconnect();
        rootObserver = null;
        observeHeading(next);
      });
      rootObserver.observe(document.body, { childList: true, subtree: true });
    }

    return () => {
      rootObserver?.disconnect();
      headingObserver?.disconnect();
    };
  }, [pathname, focusOnMount]);
}
