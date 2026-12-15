import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { renderWithQuery as render } from "../test/query";
import { AppShell, navSectionForPath } from "./AppShell";

function StubPage() {
  return <h1>Stub page</h1>;
}

function BoomPage(): never {
  throw new Error("stub render failure");
}

function renderShell(initialPath: string) {
  return render(
    <MemoryRouter initialEntries={[initialPath]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route element={<AppShell />}>
            <Route path="*" element={<StubPage />} />
          </Route>
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

function renderShellWithBoom() {
  return render(
    <MemoryRouter initialEntries={["/"]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<BoomPage />} />
            <Route path="*" element={<StubPage />} />
          </Route>
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe("navSectionForPath", () => {
  it("resolves exact, nested, episode and unknown paths from route metadata", () => {
    expect(navSectionForPath("/")?.label).toBe("Dashboard");
    expect(navSectionForPath("/shows")?.label).toBe("Shows");
    expect(navSectionForPath("/shows/abc-123")?.label).toBe("Shows");
    expect(navSectionForPath("/shows/abc-123/people")?.label).toBe("Shows");
    expect(navSectionForPath("/shows/abc-123/unknown")?.label).toBe("Shows");
    expect(navSectionForPath("/episodes/abc-123")?.label).toBe("Shows");
    expect(navSectionForPath("/episodes/abc-123/mapping")?.label).toBe("Shows");
    expect(navSectionForPath("/jobs")?.label).toBe("Jobs");
    expect(navSectionForPath("/unknown-deep/path")?.label).toBeUndefined();
  });
});

describe("AppShell", () => {
  it("marks the exact route with aria-current=page and shows its section label", () => {
    const { container } = renderShell("/shows");
    expect(screen.getByRole("link", { name: "Shows" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "Dashboard" })).not.toHaveAttribute("aria-current");
    expect(container.querySelector("main > header")).not.toBeNull();
    expect(screen.getByText("Shows", { selector: "p" })).toBeVisible();
  });

  it("marks the parent section with aria-current=true on detail routes", () => {
    renderShell("/shows/abc-123/people");
    const shows = screen.getByRole("link", { name: "Shows" });
    expect(shows).toHaveAttribute("aria-current", "true");
    expect(shows).toHaveAttribute("data-nav-section", "true");
    expect(screen.getByRole("link", { name: "Dashboard" })).not.toHaveAttribute("aria-current");
  });

  it("treats episode routes as part of the Shows section", () => {
    renderShell("/episodes/abc-123/mapping");
    expect(screen.getByRole("link", { name: "Shows" })).toHaveAttribute("aria-current", "true");
  });

  it("keeps section state in sync across client-side navigation", async () => {
    const user = userEvent.setup();
    renderShell("/");
    expect(screen.getByRole("link", { name: "Dashboard" })).toHaveAttribute("aria-current", "page");

    await user.click(screen.getByRole("link", { name: "Shows" }));
    await waitFor(() =>
      expect(screen.getByRole("link", { name: "Shows" })).toHaveAttribute("aria-current", "page"),
    );
    expect(screen.getByRole("link", { name: "Dashboard" })).not.toHaveAttribute("aria-current");
  });

  it("keeps aria-current=page when navigating from a detail route to its exact section", async () => {
    const user = userEvent.setup();
    renderShell("/shows/abc-123/people");
    const shows = screen.getByRole("link", { name: "Shows" });
    expect(shows).toHaveAttribute("aria-current", "true");
    expect(shows).toHaveAttribute("data-nav-section", "true");

    await user.click(shows);
    await waitFor(() =>
      expect(screen.getByRole("link", { name: "Shows" })).toHaveAttribute("aria-current", "page"),
    );
    expect(screen.getByRole("link", { name: "Shows" })).not.toHaveAttribute("data-nav-section");
  });

  it("keeps aria-current=page when navigating from an episode route to Shows", async () => {
    const user = userEvent.setup();
    renderShell("/episodes/abc-123");
    const shows = screen.getByRole("link", { name: "Shows" });
    expect(shows).toHaveAttribute("aria-current", "true");

    await user.click(shows);
    await waitFor(() =>
      expect(screen.getByRole("link", { name: "Shows" })).toHaveAttribute("aria-current", "page"),
    );
    expect(screen.getByRole("link", { name: "Shows" })).not.toHaveAttribute("data-nav-section");
  });

  it("marks the mobile drawer copy of the section link as current", async () => {
    const user = userEvent.setup();
    renderShell("/shows/abc-123");
    await user.click(screen.getByRole("button", { name: "Open menu" }));

    const showsLinks = await screen.findAllByRole("link", { name: "Shows" });
    expect(showsLinks.length).toBeGreaterThanOrEqual(2);
    await waitFor(() => {
      for (const link of showsLinks) {
        expect(link).toHaveAttribute("aria-current", "true");
      }
    });
    await user.click(screen.getByRole("button", { name: "Close menu" }));
  });

  it("generates the nav and command palette in route metadata order", async () => {
    const user = userEvent.setup();
    const { container } = renderShell("/");
    const nav = container.querySelector('nav[aria-label="Main navigation"]');
    expect(nav).not.toBeNull();
    const links = [...(nav?.querySelectorAll("a") ?? [])];
    expect(links.map((link) => [link.getAttribute("href"), link.textContent?.trim()])).toEqual([
      ["/", "Dashboard"],
      ["/shows", "Shows"],
      ["/jobs", "Jobs"],
      ["/models", "Models"],
      ["/settings", "Settings"],
    ]);

    await user.keyboard("{Control>}k{/Control}");
    const listbox = await screen.findByRole("listbox", { name: "Commands" });
    const options = within(listbox).getAllByRole("option");
    expect(options.map((option) => option.lastElementChild?.textContent)).toEqual([
      "Dashboard",
      "Shows",
      "Jobs",
      "Models",
      "Settings",
    ]);
    // Non-dashboard palette rows carry their nav section as parentLabel.
    expect(options[0].textContent).toBe("Dashboard");
    expect(options[1].textContent).toContain("Shows");
  });

  it("provides a Dossier home brand link and the skip-link/main landmarks", () => {
    const { container } = renderShell("/");
    const home = screen.getByRole("link", { name: "Dossier home" });
    expect(home).toHaveAttribute("href", "/");
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute(
      "href",
      "#main-content",
    );
    expect(screen.getByRole("main")).toHaveAttribute("id", "main-content");
    expect(container.querySelector('nav[aria-label="Main navigation"]')).not.toBeNull();
  });

  it("exposes an operable theme toggle", async () => {
    const user = userEvent.setup();
    renderShell("/");
    const toggle = screen.getByRole("button", { name: /switch to (light|dark) theme/i });
    const before = toggle.getAttribute("aria-label");
    await user.click(toggle);
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: /switch to (light|dark) theme/i }),
      ).not.toHaveAttribute("aria-label", before),
    );
  });

  it("renders the shell error surface inside main when a page throws", async () => {
    renderShellWithBoom();
    expect(await screen.findByRole("alert")).toBeVisible();
    expect(screen.getByRole("button", { name: /try again/i })).toBeVisible();
    // The shell nav stays usable while the page content is in error.
    expect(screen.getByRole("link", { name: "Shows" })).toBeVisible();
  });
});
