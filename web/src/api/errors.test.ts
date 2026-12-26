import { parseApiErrorBody } from "@jakeperalta7/ui-components/lib/http";
import {
  type CanonicalErrorEnvelope,
  errorEnvelopes,
} from "@jakeperalta7/ui-components/test/errorEnvelopes";
import { describe, expect, it } from "vitest";
import { ApiError, errorMessage, errorText, operatorMessage } from "./errors";

// This file is the keeper for operator wording: downstream tests assert only
// jargon absence + key verbs, never the exact mapped sentences.
describe("errorText", () => {
  it("uses an Error message and falls back for non-Error values", () => {
    expect(errorText(new Error("boom"), "fallback")).toBe("boom");
    expect(errorText("boom", "fallback")).toBe("fallback");
    expect(errorText(null, "fallback")).toBe("fallback");
    expect(errorText(undefined, "fallback")).toBe("fallback");
  });
});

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

  it("sanitises canonical per-field messages without jargon", () => {
    const result = errorMessage(
      {
        errors: [
          {
            field: "voiceprint",
            code: "invalid",
            detail: "no voiceprint for cluster 'mic:host'; run embed_voices first",
          },
        ],
      },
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

describe("shared ApiError normalization", () => {
  it("is the one error class re-exported by errors.ts", () => {
    expect(parseApiErrorBody({}, { status: 400 })).toBeInstanceOf(ApiError);
  });

  it("normalizes the canonical envelope into code/detail/fields", () => {
    const body = {
      type: "about:blank",
      title: "Unprocessable Content",
      status: 422,
      detail: "request validation failed",
      code: "ValidationError",
      errors: [{ field: "name", code: "missing", detail: "is required" }],
    };
    const error = parseApiErrorBody(body, { status: 422 });
    expect(error.status).toBe(422);
    expect(error.code).toBe("ValidationError");
    expect(error.detail).toBe("request validation failed");
    expect(error.message).toBe("request validation failed");
    expect(error.fields).toEqual({ name: ["is required"] });
    expect(error.body).toBe(body);
  });

  it("keeps the status fallback code and empty fields for a non-envelope body", () => {
    const error = parseApiErrorBody("boom", { status: 500 });
    expect(error.code).toBe("http_500");
    expect(error.detail).toBeUndefined();
    expect(error.fields).toEqual({});
    expect(error.errors).toEqual([]);
  });

  it("reads the canonical members and derives fields from errors", () => {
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
    const error = parseApiErrorBody(canonical, { status: 422, requestId: "corr-123" });
    expect(error.title).toBe("Unprocessable Entity");
    expect(error.code).toBe("ValidationError");
    expect(error.detail).toBe("request validation failed");
    expect(error.requestId).toBe("corr-123");
    expect(error.errors).toEqual([{ field: "name", code: "missing", detail: "Field required" }]);
    expect(error.fields.name).toContain("Field required");
  });

  it("prefers canonical field errors, then detail and title", () => {
    const canonical = {
      title: "Unprocessable Entity",
      detail: "request validation failed",
      errors: [{ field: "name", code: "missing", detail: "Field required" }],
    };
    expect(errorMessage(canonical, "fallback")).toBe("Field required");
    expect(errorMessage({ detail: "job not found" }, "fallback")).toBe("job not found");
    expect(errorMessage({ title: "Not Found" }, "fallback")).toBe("Not Found");
  });

  it("falls back for legacy-only and non-object bodies", () => {
    expect(errorMessage({ fields: { name: "is required" } }, "fallback")).toBe("fallback");
    expect(errorMessage({ message: "boom" }, "fallback")).toBe("fallback");
    expect(errorMessage("bare text", "fallback")).toBe("fallback");
  });
});

describe("shared canonical envelope table", () => {
  it.each(Object.entries(errorEnvelopes))(
    "decodes the %s problem document",
    (status, body: CanonicalErrorEnvelope) => {
      // Canonical-only: the legacy `fields` map never appears on the wire.
      expect(body).not.toHaveProperty("fields");

      const message = errorMessage(body, "fallback");
      expect(message).not.toBe("fallback");

      const error = parseApiErrorBody(body, { status: Number(status) });
      expect(error.status).toBe(Number(status));
      expect(error.status).toBe(body.status);
      expect(error.title).toBe(body.title);
      expect(error.code).toBe(body.code);
      expect(error.detail).toBe(body.detail);
      expect(error.requestId).toBe(body.request_id);
      if (body.errors) {
        expect(error.errors).toEqual(expect.arrayContaining(body.errors));
        expect(Object.keys(error.fields)).toEqual(
          expect.arrayContaining(body.errors.map((entry) => entry.field)),
        );
      } else {
        expect(error.errors).toEqual([]);
        expect(error.fields).toEqual({});
      }
    },
  );
});
