import { useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';

const APP_NAME = 'Dossier';

function mainHeading(): HTMLElement | null {
  return (
    document.querySelector<HTMLElement>('main h1') ??
    document.querySelector<HTMLElement>('h1')
  );
}

/**
 * Keep `document.title` and keyboard focus in step with client-side routing.
 * Every page shell renders an `h1`; after a route change focus moves there so
 * the next Tab starts from the new page. The first mount only sets the title:
 * stealing focus on load would fight the browser's own focus and break tests
 * that render a route deep in the tree. No-op for focus when no heading exists.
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
    const heading = mainHeading();
    const applyTitle = () => {
      const title = heading?.textContent?.trim();
      document.title = title ? `${title} · ${APP_NAME}` : APP_NAME;
    };
    applyTitle();

    if (previousPath.current !== pathname) {
      previousPath.current = pathname;
      if (heading) {
        heading.tabIndex = -1;
        heading.focus();
      }
    }

    if (!heading) return;
    const observer = new MutationObserver(applyTitle);
    observer.observe(heading, {
      childList: true,
      characterData: true,
      subtree: true,
    });
    return () => observer.disconnect();
  }, [pathname]);
}
