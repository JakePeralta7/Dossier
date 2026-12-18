import { describe, expect, it } from "vitest";

import type { ApiPath } from "./paths";

// Compile-time contract (enforced by `pnpm run typecheck`): ApiPath is the
// generated OpenAPI path surface, so an undocumented URL must not typecheck.
// The @ts-expect-error turns into a typecheck failure if the constraint ever
// loosens back to plain string.
describe("ApiPath", () => {
  it("accepts documented paths and rejects undocumented ones", () => {
    const documented: ApiPath = "/api/shows";
    const templated: ApiPath = `/api/episodes/${"id"}/tracks?limit=10&offset=0`;
    // @ts-expect-error - "/api/not-a-route" is not in the generated OpenAPI paths
    const undocumented: ApiPath = "/api/not-a-route";

    expect(documented).toBe("/api/shows");
    expect(templated).toBe("/api/episodes/id/tracks?limit=10&offset=0");
    expect(undocumented).toBe("/api/not-a-route");
  });
});
