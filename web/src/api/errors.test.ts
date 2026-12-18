import { describe, expect, it } from "vitest";
import envelopesTable from "./error-envelopes.contract.json";
import { ApiError, errorMessage, operatorMessage } from "./errors";

interface EnvelopeBody {
  type: string;
  title: string;
  status: number;
  detail: string;
  instance?: string;
  code: string;
  request_id?: string;
  errors?: { field: string; code: string; detail: string }[];
  fields?: Record<string, string>;
}

// The same table is validated by tests/test_api.py against ErrorOut.
const envelopes: Record<string, EnvelopeBody> = envelopesTable;

// This file is the keeper for operator wording: downstream tests assert only
// jargon absence + key verbs, never the exact mapped sentences.
describe("operatorMessage", () => {
  it.each([
    ["analysis/voiceprints.json is missing; run embed_voices first"],
    ["analysis/voiceprints.json is not valid JSON; run embed_voices first"],
    ["analysis/voiceprints.json must contain a top-level list; run embed_voices first"],
    ["no voiceprint for cluster 'mic:host'; run embed_voices first"],
    ["missing voiceprints.json"],
    ["no voiceprint entries"],
  ])("maps a missing voice analysis detail without jargon: %s", (detail) => {
    const result = operatorMessage(detail);
    expect(result).toMatch(/not run yet/);
    expect(result).toMatch(/Embed voices/);
    expect(result).not.toContain("embed_voices");
    expect(result).not.toContain("voiceprints.json");
  });

  it.each([
    ["voiceprint for cluster 'mic:host' has dimension 128, expected 192; re-run embed_voices"],
    ["voiceprint for cluster 'mic:host' has 128 dimensions, expected 192; re-run embed_voices"],
    ["cluster 'mic:host': voiceprint dimension 128 is not 192"],
  ])("maps a voiceprint dimension mismatch without jargon: %s", (detail) => {
    const result = operatorMessage(detail);
    expect(result).toMatch(/Embed voices/);
    expect(result).not.toContain("embed_voices");
    expect(result).not.toContain("dimension");
  });

  it.each([
    [
      "voiceprint for cluster 'mic:host' was made by 'eres2net', not the configured voice backend 'ecapa'; re-run embed_voices",
    ],
    ["cluster 'mic:host': voiceprint model 'eres2net' is not the configured 'ecapa'"],
  ])("maps a voiceprint model mismatch without model-internal names: %s", (detail) => {
    const result = operatorMessage(detail);
    expect(result).toMatch(/Embed voices/);
    expect(result).not.toContain("embed_voices");
    expect(result).not.toContain("eres2net");
    expect(result).not.toContain("ecapa");
  });

  it.each([
    ["voiceprint for cluster 'mic:host' has no vector; run embed_voices first"],
    ["voiceprint for cluster 'mic:host' contains a non-numeric value; re-run embed_voices"],
    ["voiceprint for cluster 'mic:host' is a zero vector; re-run embed_voices"],
    ["cluster 'mic:host': voiceprint has no usable vector"],
  ])("maps an incomplete voice analysis detail without jargon: %s", (detail) => {
    const result = operatorMessage(detail);
    expect(result).toMatch(/incomplete/);
    expect(result).toMatch(/Embed voices/);
    expect(result).not.toContain("embed_voices");
    expect(result).not.toContain("vector");
    expect(result).not.toContain("non-numeric");
  });

  it("maps identity skip reasons to plain wording without jargon", () => {
    const mismatch = operatorMessage("track embedding model mismatch");
    expect(mismatch).toMatch(/different model/);
    expect(mismatch).not.toContain("mismatch");
    expect(mismatch).not.toContain("embedding");

    const noFaceData = operatorMessage("track without embedding");
    expect(noFaceData).toMatch(/no face data/);
    expect(noFaceData).not.toContain("embedding");

    expect(operatorMessage("face identity not configured")).toMatch(/not set up/);

    const noVoiceprints = operatorMessage("no show voiceprints");
    expect(noVoiceprints).toMatch(/voice samples/);
    expect(noVoiceprints).not.toContain("voiceprints");

    const noFaceprints = operatorMessage("no faceprints");
    expect(noFaceprints).toMatch(/face samples/);
    expect(noFaceprints).not.toContain("faceprints");

    expect(operatorMessage("no current turns")).toMatch(/speaker turns/);
    expect(operatorMessage("stale cluster 'mic:host': no speaker turns")).toMatch(/speaker turns/);
    expect(operatorMessage("cluster 'mic:host' no longer exists in this episode")).toMatch(
      /no longer in the episode/,
    );
  });

  it("passes unknown messages through unchanged", () => {
    expect(operatorMessage("training is not supported for face")).toBe(
      "training is not supported for face",
    );
    expect(operatorMessage("job not found")).toBe("job not found");
  });
});

describe("errorMessage", () => {
  it("sanitises a backend detail string without jargon", () => {
    const result = errorMessage(
      { detail: "analysis/voiceprints.json is missing; run embed_voices first" },
      "fallback",
    );
    expect(result).toMatch(/not run yet/);
    expect(result).not.toContain("embed_voices");
    expect(result).not.toContain("voiceprints.json");
  });

  it("sanitises per-field messages without jargon", () => {
    const result = errorMessage(
      { fields: { voiceprint: "no voiceprint for cluster 'mic:host'; run embed_voices first" } },
      "fallback",
    );
    expect(result).toMatch(/not run yet/);
    expect(result).not.toContain("embed_voices");
  });

  it("keeps plain details and the fallback unchanged", () => {
    expect(errorMessage({ detail: "job not found" }, "fallback")).toBe("job not found");
    expect(errorMessage({}, "fallback")).toBe("fallback");
    expect(errorMessage(null, "fallback")).toBe("fallback");
  });
});

describe("ApiError dual-read fields", () => {
  it("derives code/detail/fields from the house envelope additively", () => {
    const body = {
      code: "ValidationError",
      detail: "request validation failed",
      fields: { name: "is required" },
    };
    const error = new ApiError(422, "is required", body);
    expect(error.status).toBe(422);
    expect(error.message).toBe("is required");
    expect(error.body).toBe(body);
    expect(error.code).toBe("ValidationError");
    expect(error.detail).toBe("request validation failed");
    expect(error.fields).toEqual({ name: "is required" });
    expect(error.cause).toBeUndefined();
  });

  it("leaves code/detail/fields undefined for a non-envelope body", () => {
    const error = new ApiError(500, "Request failed (500)", "boom");
    expect(error.code).toBeUndefined();
    expect(error.detail).toBeUndefined();
    expect(error.fields).toBeUndefined();
  });

  it("explicit client-side code wins and records the cause", () => {
    const cause = new Error("aborted");
    const error = new ApiError(
      0,
      "Request timed out after 30s. Try again.",
      undefined,
      cause,
      "timeout_error",
    );
    expect(error.code).toBe("timeout_error");
    expect(error.detail).toBe("timeout_error");
    expect(error.cause).toBe(cause);
  });
});

describe("canonical problem envelope", () => {
  const canonical = {
    type: "about:blank",
    title: "Unprocessable Entity",
    status: 422,
    detail: "request validation failed",
    instance: "/api/shows",
    code: "ValidationError",
    request_id: "corr-123",
    errors: [{ field: "name", code: "missing", detail: "Field required" }],
  };

  it("decodes the canonical members and derives the legacy fields map", () => {
    const error = new ApiError(422, "Field required", canonical);
    expect(error.type).toBe("about:blank");
    expect(error.title).toBe("Unprocessable Entity");
    expect(error.code).toBe("ValidationError");
    expect(error.detail).toBe("request validation failed");
    expect(error.requestId).toBe("corr-123");
    expect(error.errors).toEqual([{ field: "name", code: "missing", detail: "Field required" }]);
    expect(error.fields).toEqual({ name: "Field required" });
  });

  it("keeps reading the legacy fields map when there is no errors array", () => {
    const error = new ApiError(422, "is required", {
      code: "ValidationError",
      detail: "request validation failed",
      fields: { name: "is required" },
    });
    expect(error.errors).toBeUndefined();
    expect(error.fields).toEqual({ name: "is required" });
  });

  it("prefers canonical field errors, then legacy fields, then detail and title", () => {
    expect(errorMessage(canonical, "fallback")).toBe("Field required");
    expect(
      errorMessage({ detail: "request validation failed", fields: { name: "is required" } }, "f"),
    ).toBe("is required");
    expect(errorMessage({ detail: "job not found" }, "fallback")).toBe("job not found");
    expect(errorMessage({ title: "Not Found" }, "fallback")).toBe("Not Found");
  });

  it("still accepts a bare legacy message and the fallback", () => {
    expect(errorMessage({ message: "boom" }, "fallback")).toBe("boom");
    expect(errorMessage("bare text", "fallback")).toBe("fallback");
  });
});

describe("shared canonical envelope table", () => {
  it.each(Object.entries(envelopes))("decodes the %s problem document", (status, body) => {
    const message = errorMessage(body, "fallback");
    expect(message).not.toBe("fallback");

    const error = new ApiError(Number(status), message, body);
    expect(error.status).toBe(Number(status));
    expect(error.status).toBe(body.status);
    expect(error.type).toBe(body.type);
    expect(error.title).toBe(body.title);
    expect(error.code).toBe(body.code);
    expect(error.detail).toBe(body.detail);
    expect(error.requestId).toBe(body.request_id);
    expect(error.errors).toEqual(body.errors);
    expect(error.fields).toEqual(body.fields);
  });
});
