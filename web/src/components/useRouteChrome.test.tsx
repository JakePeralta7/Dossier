import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StrictMode, useEffect, useState } from "react";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { renderWithQuery as render } from "../test/query";
import { useRouteChrome } from "./useRouteChrome";

function Chrome() {
  useRouteChrome();
  return null;
}

function Page({ title, to }: { title: string; to: string }) {
  return (
    <>
      <h1>{title}</h1>
      <Link to={to}>Continue</Link>
      <Link to="/deferred">Deferred</Link>
    </>
  );
}

function AsyncTitle() {
  const [title, setTitle] = useState("Loading");
  useEffect(() => {
    const timer = setTimeout(() => setTitle("Loaded"), 0);
    return () => clearTimeout(timer);
  }, []);
  return <h1>{title}</h1>;
}

function DeferredHeading() {
  const [title, setTitle] = useState<string | null>(null);
  useEffect(() => {
    const timer = setTimeout(() => setTitle("Deferred"), 0);
    return () => clearTimeout(timer);
  }, []);
  if (!title) return <p>Loading page</p>;
  return (
    <>
      <h1>{title}</h1>
      <Link to="/">Home</Link>
    </>
  );
}

function renderApp(initial: string) {
  render(
    <StrictMode>
      <MemoryRouter initialEntries={[initial]}>
        <Chrome />
        <Routes>
          <Route path="/" element={<Page title="Dashboard" to="/shows" />} />
          <Route path="/shows" element={<Page title="Shows" to="/" />} />
          <Route
            path="/blank"
            element={
              <>
                <p>No heading here</p>
                <Link to="/">Home</Link>
              </>
            }
          />
          <Route path="/async" element={<AsyncTitle />} />
          <Route path="/deferred" element={<DeferredHeading />} />
        </Routes>
      </MemoryRouter>
    </StrictMode>,
  );
}

describe("useRouteChrome", () => {
  it("sets the title on first mount without stealing focus", () => {
    renderApp("/");
    expect(document.title).toBe("Dashboard · Dossier");
    expect(screen.getByRole("heading", { name: "Dashboard" })).not.toHaveFocus();
  });

  it("updates the title and focuses the heading after a route change", async () => {
    const user = userEvent.setup();
    renderApp("/");
    await user.click(screen.getByRole("link", { name: "Continue" }));

    await waitFor(() => expect(document.title).toBe("Shows · Dossier"));
    expect(screen.getByRole("heading", { name: "Shows" })).toHaveFocus();
  });

  it("sets the title and does not throw when the route has no heading", async () => {
    const user = userEvent.setup();
    renderApp("/blank");
    expect(document.title).toBe("Dossier");
    await user.click(screen.getByRole("link", { name: "Home" }));
    await waitFor(() => expect(document.title).toBe("Dashboard · Dossier"));
  });

  it("follows the heading when its text changes after the route renders", async () => {
    renderApp("/async");
    await waitFor(() => expect(document.title).toBe("Loaded · Dossier"));
  });

  it("waits for a lazy route's heading on first mount without stealing focus", async () => {
    renderApp("/deferred");
    expect(await screen.findByRole("heading", { name: "Deferred" })).toBeVisible();
    await waitFor(() => expect(document.title).toBe("Deferred · Dossier"));
    expect(screen.getByRole("heading", { name: "Deferred" })).not.toHaveFocus();
  });

  it("sets the title and focuses a lazy route's heading once it appears after navigation", async () => {
    const user = userEvent.setup();
    renderApp("/");
    await user.click(screen.getByRole("link", { name: "Deferred" }));
    expect(await screen.findByRole("heading", { name: "Deferred" })).toBeVisible();
    await waitFor(() => expect(document.title).toBe("Deferred · Dossier"));
    expect(screen.getByRole("heading", { name: "Deferred" })).toHaveFocus();
  });
});
