import { afterEach, describe, expect, it } from "vitest";
import { getCsrfToken, setCsrfToken } from "./csrf";

afterEach(() => {
  setCsrfToken(null);
});

describe("csrf token store", () => {
  it("exports only the live accessors", async () => {
    const module = await import("./csrf");
    expect(Object.keys(module).sort()).toEqual(["getCsrfToken", "setCsrfToken"]);
  });

  it("normalizes token input to a string or null", () => {
    setCsrfToken("token");
    expect(getCsrfToken()).toBe("token");
    setCsrfToken(undefined);
    expect(getCsrfToken()).toBeNull();
    setCsrfToken(null);
    expect(getCsrfToken()).toBeNull();
  });
});
