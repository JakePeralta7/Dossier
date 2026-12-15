import type { ApiErrorBody } from "./types";

/**
 * A failed API response carrying its HTTP status and decoded error envelope.
 *
 * Additive dual-read (DT5): code, detail and fields are derived from the
 * house {code, detail, fields?} envelope when the body carries one, so
 * existing constructions (status/body/message) keep working unchanged.
 * Client-side failures (timeout/network, status 0) pass an explicit code;
 * their detail holds that machine code while message stays the plain
 * operator sentence consumers display.
 */
export class ApiError extends Error {
  status: number;
  body: unknown;
  /** Machine code from the envelope (body.code), or a client-side code such as timeout_error. */
  code?: string;
  /** Raw envelope detail (or message) when present; the client-side code for status-0 failures. */
  detail?: string;
  /** Per-field validation messages from the envelope, when present. */
  fields?: Record<string, string>;
  /**
   * Original failure behind a client-side (status 0) error: the fetch or
   * body-read rejection. Undefined for HTTP responses.
   */
  declare cause?: unknown;

  constructor(status: number, message: string, body: unknown, cause?: unknown, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    if (body && typeof body === "object") {
      const record = body as Record<string, unknown>;
      if (typeof record.code === "string" && record.code) this.code = record.code;
      if (typeof record.detail === "string") this.detail = record.detail;
      else if (typeof record.message === "string") this.detail = record.message;
      if (record.fields && typeof record.fields === "object" && !Array.isArray(record.fields)) {
        this.fields = record.fields as Record<string, string>;
      }
    }
    if (code !== undefined) {
      this.code = code;
      this.detail = code;
    }
    if (cause !== undefined) {
      this.cause = cause;
    }
  }
}

/**
 * Plain operator wording for the backend detail strings operators should
 * never have to decode: voiceprint artifact problems, embedding
 * size/model mismatches and the identity skip reasons. Anything outside
 * these known patterns passes through unchanged, so unfamiliar (and
 * already plain) backend messages keep their wording.
 */
export function operatorMessage(message: string): string {
  if (/track embedding model mismatch/i.test(message)) {
    return "Some face tracks were analyzed with a different model and cannot be matched yet.";
  }
  if (/track without embedding/i.test(message)) {
    return "Some face tracks have no face data yet.";
  }
  if (/dimension/i.test(message) && /(voiceprint|embedder)/i.test(message)) {
    return "The voice sample uses a different size than expected. Run Embed voices again.";
  }
  if (/voiceprint/i.test(message) && /(was made by|model|configured.*backend)/i.test(message)) {
    return "The voice sample was created with a different voice model. Run Embed voices again.";
  }
  if (/no usable vector|has no vector|zero vector|non-numeric/i.test(message)) {
    return "The voice analysis is incomplete. Run Embed voices again.";
  }
  if (/face identity not configured/i.test(message)) {
    return "Face matching is not set up yet.";
  }
  if (/no show voiceprints/i.test(message)) {
    return "No enrolled voice samples for this show yet.";
  }
  if (/no faceprints/i.test(message)) {
    return "No enrolled face samples for this show yet.";
  }
  if (/stale cluster|no current turns|has no speaker turns/i.test(message)) {
    return "No speaker turns are available for this speaker yet.";
  }
  if (/no longer exists/i.test(message)) {
    return "This speaker is no longer in the episode.";
  }
  if (
    /voiceprints\.json|no voiceprint entries|no voiceprint for cluster|embed_voices/i.test(message)
  ) {
    return "Voice analysis has not run yet. Run Embed voices or Analyze episode first.";
  }
  return message;
}

/**
 * The human message from one `ErrorOut` envelope.
 *
 * Validation failures carry per-field messages, so those win over `detail`,
 * which is only the generic summary. Known backend detail patterns are
 * mapped to plain operator wording via {@link operatorMessage}.
 */
export function errorMessage(body: unknown, fallback: string): string {
  if (body && typeof body === "object") {
    const record = body as Partial<ApiErrorBody> & Record<string, unknown>;
    if (record.fields && typeof record.fields === "object") {
      const messages = Object.values(record.fields)
        .filter((value): value is string => typeof value === "string")
        .map((value) => operatorMessage(value));
      if (messages.length > 0) return messages.join("; ");
    }
    if (typeof record.detail === "string") return operatorMessage(record.detail);
    if (typeof record.message === "string") return operatorMessage(record.message);
  }
  return fallback;
}
