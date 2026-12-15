import { useEffect, useRef } from "react";
import { useLocation } from "react-router-dom";

const APP_NAME = "Dossier";

function mainHeading(): HTMLElement | null {
  return (
    document.querySelector<HTMLElement>("main h1") ?? document.querySelector<HTMLElement>("h1")
  );
}

/**
 * Keep `document.title` and keyboard focus in step with client-side routing.
 * Every page shell renders an `h1`; after a route change focus moves there so
 * the next Tab starts from the new page. The first mount only sets the title:
 * stealing focus on load would fight the browser's own focus and break tests
 * that render a route deep in the tree. No-op for focus when no heading exists.
 *
 * Lazy routes render a Suspense fallback without an h1 before their page chunk
 * resolves, so when no heading is present when the effect runs, watch for the
 * route's h1 to appear and then apply the title and (on navigation) focus it.
 *
 * The heading text can change after the route renders (data loading), so the
 * title follows the heading instead of being frozen at navigation time.
 */
export function useRouteChrome(): void {
  const { pathname } = useLocation();
  // Track the path rather than a first-run boolean: StrictMode runs effects
  // twice on mount and a boolean would make the second run steal focus.
  const previousPath = useRef(pathname);

  useEffect(() => {
    const shouldFocus = previousPath.current !== pathname;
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
      if (shouldFocus) {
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
  }, [pathname]);
}
