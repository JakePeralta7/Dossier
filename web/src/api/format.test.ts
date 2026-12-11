import { describe, expect, it } from 'vitest';
import { formatClock, formatDateTime, isEpisodeUuid } from './format';

describe('isEpisodeUuid', () => {
  it('accepts hyphenated, braced and dashless UUID spellings', () => {
    expect(isEpisodeUuid('123e4567-e89b-12d3-a456-426614174000')).toBe(true);
    expect(isEpisodeUuid('{123e4567-e89b-12d3-a456-426614174000}')).toBe(true);
    expect(isEpisodeUuid('123e4567e89b12d3a456426614174000')).toBe(true);
    expect(isEpisodeUuid('123E4567-E89B-12D3-A456-426614174000')).toBe(true);
  });

  it('rejects non-UUID values', () => {
    expect(isEpisodeUuid('not-a-uuid')).toBe(false);
    expect(isEpisodeUuid('')).toBe(false);
    expect(isEpisodeUuid('123e4567e89b12d3a45642661417400')).toBe(false);
    expect(isEpisodeUuid('{123e4567-e89b-12d3-a456-426614174000')).toBe(false);
  });
});

describe('formatClock', () => {
  it('formats episode time as padded mm:ss, flooring fractional seconds', () => {
    expect(formatClock(0)).toBe('00:00');
    expect(formatClock(2)).toBe('00:02');
    expect(formatClock(65)).toBe('01:05');
    expect(formatClock(59.9)).toBe('00:59');
    expect(formatClock(3661)).toBe('61:01');
  });

  it('renders invalid input as --:--', () => {
    expect(formatClock(-1)).toBe('--:--');
    expect(formatClock(Number.NaN)).toBe('--:--');
    expect(formatClock(Number.POSITIVE_INFINITY)).toBe('--:--');
  });
});

describe('formatDateTime', () => {
  it('formats a valid ISO value with the locale string', () => {
    expect(formatDateTime('2026-01-02T03:04:05Z')).toBe(
      new Date('2026-01-02T03:04:05Z').toLocaleString(),
    );
  });

  it('returns null for absent or invalid values', () => {
    expect(formatDateTime(null)).toBeNull();
    expect(formatDateTime(undefined)).toBeNull();
    expect(formatDateTime('')).toBeNull();
    expect(formatDateTime('not-a-date')).toBeNull();
  });
});
