import type { ApiErrorBody } from './types';

/** A failed API response carrying its HTTP status and decoded error envelope. */
export class ApiError extends Error {
  status: number;
  body: unknown;

  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

/**
 * The human message from one `ErrorOut` envelope.
 *
 * Validation failures carry per-field messages, so those win over `detail`,
 * which is only the generic summary.
 */
export function errorMessage(body: unknown, fallback: string): string {
  if (body && typeof body === 'object') {
    const record = body as Partial<ApiErrorBody> & Record<string, unknown>;
    if (record.fields && typeof record.fields === 'object') {
      const messages = Object.values(record.fields).filter(
        (value): value is string => typeof value === 'string',
      );
      if (messages.length > 0) return messages.join('; ');
    }
    if (typeof record.detail === 'string') return record.detail;
    if (typeof record.message === 'string') return record.message;
  }
  return fallback;
}
