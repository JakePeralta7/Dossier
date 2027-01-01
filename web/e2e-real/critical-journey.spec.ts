import { expect, test } from "@playwright/test";

/**
 * Real-backend critical journey: no page.route mocks, no fixed sleeps.
 *
 * Auth-enabled Dossier (OIDC through the loopback test provider) starts
 * unauthenticated, the operator signs in through the real authorization-code +
 * PKCE callback, creates a show and a season through CSRF-protected API
 * mutations, and reloads to confirm the Postgres-backed state and session
 * persist.
 */
test("operator signs in through OIDC then creates a show and season", async ({ page }) => {
  const showName = `E2E Critical Journey ${Date.now()}`;
  const seasonName = "Season 1";

  await page.goto("/ui/shows");
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  const signIn = page.getByRole("link", { name: "Continue with single sign-on" });
  await expect(signIn).toBeVisible();

  await signIn.click();
  await expect(page).toHaveURL(/\/ui\/shows$/);
  await expect(page.getByRole("heading", { name: "Shows", exact: true })).toBeVisible();
  await expect(page.getByText("E2E Operator")).toBeVisible();

  await page.getByRole("button", { name: "New show" }).first().click();
  const showDialog = page.getByRole("dialog", { name: "New show" });
  await expect(showDialog).toBeVisible();
  await showDialog.getByLabel("Name").fill(showName);
  await showDialog.getByRole("button", { name: "Create show" }).click();
  await expect(showDialog).toBeHidden();

  const showLink = page.getByRole("link", { name: showName });
  await expect(showLink).toBeVisible();
  await showLink.click();
  await expect(page.getByRole("heading", { name: showName })).toBeVisible();

  await page.getByRole("button", { name: "New season" }).click();
  const seasonDialog = page.getByRole("dialog", { name: "New season" });
  await expect(seasonDialog).toBeVisible();
  await seasonDialog.getByLabel("Season name").fill(seasonName);
  await seasonDialog.getByRole("button", { name: "Create season" }).click();
  await expect(seasonDialog).toBeHidden();
  await expect(page.getByRole("region", { name: seasonName })).toBeVisible();

  await page.reload();
  await expect(page.getByRole("heading", { name: showName })).toBeVisible();
  await expect(page.getByRole("region", { name: seasonName })).toBeVisible();
  await expect(page.getByText("E2E Operator")).toBeVisible();
});
