import {
  AppLayout,
  Button,
  type NavFooterLink,
  type NavItem,
  type PaletteItem,
  useTheme,
} from "@ui";
import { Toaster } from "@ui/adapters/sonner";
import {
  Boxes,
  Clapperboard,
  Cog,
  ExternalLink,
  LayoutDashboard,
  ListChecks,
  Moon,
  Sun,
} from "lucide-react";
import { useLayoutEffect } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import "./app-shell.css";
import { useRouteChrome } from "./useRouteChrome";

const items: NavItem[] = [
  { path: "/", label: "Dashboard", icon: LayoutDashboard },
  { path: "/shows", label: "Shows", icon: Clapperboard },
  { path: "/jobs", label: "Jobs", icon: ListChecks },
  { path: "/models", label: "Models", icon: Boxes },
  { path: "/settings", label: "Settings", icon: Cog },
];

const paletteItems: PaletteItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/shows", label: "Shows", icon: Clapperboard, parentLabel: "Shows" },
  { to: "/jobs", label: "Jobs", icon: ListChecks, parentLabel: "Jobs" },
  { to: "/models", label: "Models", icon: Boxes, parentLabel: "Models" },
  { to: "/settings", label: "Settings", icon: Cog, parentLabel: "Settings" },
];

const footerLinks: NavFooterLink[] = [
  {
    href: "https://github.com/JakePeralta7/Dossier",
    label: "GitHub",
    title: "View Dossier on GitHub",
    icon: <ExternalLink size={16} />,
  },
];

/**
 * The nav section a pathname belongs to, derived only from the shell's own
 * item list. Detail routes have no exact nav item, so the longest non-root
 * prefix wins; episode routes sit under Shows in the route hierarchy
 * (shows -> episode -> editor, as in the editor breadcrumb trail), so they
 * resolve to Shows instead of leaving the nav with no current section.
 */
export function navSectionForPath(pathname: string): NavItem | undefined {
  if (pathname === "/") {
    return items[0];
  }
  if (pathname.startsWith("/episodes/")) {
    return items.find((item) => item.path === "/shows");
  }
  return items
    .filter(
      (item) =>
        item.path !== "/" && (pathname === item.path || pathname.startsWith(`${item.path}/`)),
    )
    .sort((a, b) => b.path.length - a.path.length)[0];
}

const NAV_SECTION_ATTRIBUTE = "data-nav-section";

/**
 * Pinned ui-components (697ed87) Nav marks `aria-current="page"` only on an
 * exact path match, so detail pages show no current section at all. Until
 * the library gains section state, sync `aria-current="true"` (current
 * section, distinct from the exact-page value React renders) plus a data
 * marker for the non-color-only CSS treatment in app-shell.css. A
 * MutationObserver re-applies the marker when Nav mounts its mobile-drawer
 * copy of the links or React re-renders fresh anchors after navigation.
 * Cleanup always removes the marker this hook added.
 */
function useNavSectionCurrent(pathname: string): void {
  useLayoutEffect(() => {
    const section = navSectionForPath(pathname);
    const marked: HTMLElement[] = [];

    const clearMarks = () => {
      for (const el of marked.splice(0)) {
        // Only remove this hook's own marks: on a detail -> exact navigation
        // React's commit has already set aria-current="page" on the same
        // anchor before this cleanup runs, and removing it would strip the
        // exact-page marker (and its [aria-current] styling) entirely.
        if (el.getAttribute("aria-current") === "true") {
          el.removeAttribute("aria-current");
        }
        if (el.getAttribute(NAV_SECTION_ATTRIBUTE) === "true") {
          el.removeAttribute(NAV_SECTION_ATTRIBUTE);
        }
      }
    };

    const sync = () => {
      clearMarks();
      if (!section || pathname === section.path) {
        return;
      }
      for (const nav of document.querySelectorAll('nav[aria-label="Main navigation"]')) {
        for (const link of nav.querySelectorAll<HTMLAnchorElement>("a[href]")) {
          if (link.pathname === section.path) {
            link.setAttribute("aria-current", "true");
            link.setAttribute(NAV_SECTION_ATTRIBUTE, "true");
            marked.push(link);
          }
        }
      }
    };

    sync();
    const observer = new MutationObserver((records) => {
      const navTouched = records.some((record) =>
        [...record.addedNodes, ...record.removedNodes].some(
          (node) =>
            node instanceof Element &&
            (node.matches('nav[aria-label="Main navigation"]') ||
              node.closest('nav[aria-label="Main navigation"]') !== null ||
              node.querySelector('nav[aria-label="Main navigation"]') !== null),
        ),
      );
      if (navTouched) {
        sync();
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });

    return () => {
      observer.disconnect();
      clearMarks();
    };
  }, [pathname]);
}

function ThemeToggle() {
  const { isDark, toggleTheme } = useTheme();
  return (
    <Button
      variant="ghost"
      size="icon"
      className="touch-target"
      onClick={toggleTheme}
      aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
      title={isDark ? "Switch to light theme" : "Switch to dark theme"}
    >
      {isDark ? <Sun size={18} /> : <Moon size={18} />}
    </Button>
  );
}

function BrandMark() {
  // Home link using only the existing "/" route. The -m-1.5/p-1.5 pair keeps
  // the 32px visual mark while expanding the hit area to 44px without
  // overflowing the collapsed (w-16) sidebar content box.
  return (
    <Link
      to="/"
      aria-label="Dossier home"
      className="focus-ring -m-1.5 grid h-11 w-11 place-items-center rounded-md p-1.5"
    >
      <span
        aria-hidden="true"
        className="grid h-8 w-8 place-items-center rounded-md bg-accent-500 text-sm font-bold text-accent-fg"
      >
        D
      </span>
    </Link>
  );
}

/**
 * Persistent shell header band. AppLayout renders the header slot inside
 * <main>, so this is a header element but not the banner landmark; the
 * section label is visual context (aria-hidden) because semantics already
 * live in the nav's aria-current and each page's own h1. Start padding
 * clears the fixed mobile hamburger below sm (640px), where the sidebar
 * (and its brand) is hidden.
 */
function ShellHeader() {
  const { pathname } = useLocation();
  const section = navSectionForPath(pathname);
  return (
    <header className="flex min-w-0 items-center justify-between gap-3 border-b border-border bg-bg-surface py-2 ps-14 pe-4 sm:ps-4">
      {section ? (
        <p aria-hidden="true" className="min-w-0 truncate text-sm font-semibold text-fg">
          {section.label}
        </p>
      ) : (
        <span />
      )}
      <div className="shrink-0">
        <ThemeToggle />
      </div>
    </header>
  );
}

export function AppShell() {
  useRouteChrome();
  const { pathname } = useLocation();
  useNavSectionCurrent(pathname);
  return (
    <AppLayout
      items={items}
      brand={<BrandMark />}
      title="Dossier"
      storageKey="dossier:sidebar-collapsed"
      paletteItems={paletteItems}
      footerLinks={footerLinks}
      header={<ShellHeader />}
      toaster={<Toaster position="bottom-right" richColors closeButton duration={4000} />}
    >
      <Outlet />
    </AppLayout>
  );
}
