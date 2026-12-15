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
});
