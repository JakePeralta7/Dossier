import type { ApiErrorBody } from "./types";

export { ApiError } from "@jakeperalta7/ui-components/lib/http";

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
    // Canonical errors are authoritative; the legacy fields map is the
    // fallback for responses from an older server.
    if (Array.isArray(record.errors)) {
      const messages = record.errors
        .map((entry) => (entry && typeof entry === "object" ? entry.detail : undefined))
        .filter((value): value is string => typeof value === "string" && value.length > 0)
        .map((value) => operatorMessage(value));
      if (messages.length > 0) return messages.join("; ");
    }
    if (record.fields && typeof record.fields === "object") {
      const messages = Object.values(record.fields)
        .filter((value): value is string => typeof value === "string")
        .map((value) => operatorMessage(value));
      if (messages.length > 0) return messages.join("; ");
    }
    if (typeof record.detail === "string") return operatorMessage(record.detail);
    if (typeof record.title === "string") return operatorMessage(record.title);
    if (typeof record.message === "string") return operatorMessage(record.message);
  }
  return fallback;
}
