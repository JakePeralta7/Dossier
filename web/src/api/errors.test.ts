import { describe, expect, it } from 'vitest';
import { errorMessage, operatorMessage } from './errors';

describe('operatorMessage', () => {
  it.each([
    ['analysis/voiceprints.json is missing; run embed_voices first'],
    ['analysis/voiceprints.json is not valid JSON; run embed_voices first'],
    ['analysis/voiceprints.json must contain a top-level list; run embed_voices first'],
    ["no voiceprint for cluster 'mic:host'; run embed_voices first"],
    ['missing voiceprints.json'],
    ['no voiceprint entries'],
  ])('maps a missing voice analysis detail to plain wording: %s', (detail) => {
    const result = operatorMessage(detail);
    expect(result).toBe(
      'Voice analysis has not run yet. Run Embed voices or Analyze episode first.',
    );
    expect(result).not.toContain('embed_voices');
    expect(result).not.toContain('voiceprints.json');
  });

  it.each([
    ["voiceprint for cluster 'mic:host' has dimension 128, expected 192; re-run embed_voices"],
    ["voiceprint for cluster 'mic:host' has 128 dimensions, expected 192; re-run embed_voices"],
    ["cluster 'mic:host': voiceprint dimension 128 is not 192"],
  ])('maps a voiceprint dimension mismatch to plain wording: %s', (detail) => {
    const result = operatorMessage(detail);
    expect(result).toBe(
      'The voice sample uses a different size than expected. Run Embed voices again.',
    );
    expect(result).not.toContain('embed_voices');
    expect(result).not.toContain('dimension');
  });

  it.each([
    [
      "voiceprint for cluster 'mic:host' was made by 'eres2net', not the configured voice backend 'ecapa'; re-run embed_voices",
    ],
    ["cluster 'mic:host': voiceprint model 'eres2net' is not the configured 'ecapa'"],
  ])('maps a voiceprint model mismatch to plain wording: %s', (detail) => {
    const result = operatorMessage(detail);
    expect(result).toBe(
      'The voice sample was created with a different voice model. Run Embed voices again.',
    );
    expect(result).not.toContain('eres2net');
    expect(result).not.toContain('ecapa');
  });

  it.each([
    ["voiceprint for cluster 'mic:host' has no vector; run embed_voices first"],
    ["voiceprint for cluster 'mic:host' contains a non-numeric value; re-run embed_voices"],
    ["voiceprint for cluster 'mic:host' is a zero vector; re-run embed_voices"],
    ["cluster 'mic:host': voiceprint has no usable vector"],
  ])('maps an incomplete voice analysis detail to plain wording: %s', (detail) => {
    expect(operatorMessage(detail)).toBe(
      'The voice analysis is incomplete. Run Embed voices again.',
    );
  });

  it('maps identity skip reasons to plain wording', () => {
    expect(operatorMessage('track embedding model mismatch')).toBe(
      'Some face tracks were analyzed with a different model and cannot be matched yet.',
    );
    expect(operatorMessage('track without embedding')).toBe(
      'Some face tracks have no face data yet.',
    );
    expect(operatorMessage('face identity not configured')).toBe(
      'Face matching is not set up yet.',
    );
    expect(operatorMessage('no show voiceprints')).toBe(
      'No enrolled voice samples for this show yet.',
    );
    expect(operatorMessage('no faceprints')).toBe(
      'No enrolled face samples for this show yet.',
    );
    expect(operatorMessage('no current turns')).toBe(
      'No speaker turns are available for this speaker yet.',
    );
    expect(operatorMessage("stale cluster 'mic:host': no speaker turns")).toBe(
      'No speaker turns are available for this speaker yet.',
    );
    expect(operatorMessage("cluster 'mic:host' no longer exists in this episode")).toBe(
      'This speaker is no longer in the episode.',
    );
  });

  it('passes unknown messages through unchanged', () => {
    expect(operatorMessage('training is not supported for face')).toBe(
      'training is not supported for face',
    );
    expect(operatorMessage('job not found')).toBe('job not found');
  });
});

describe('errorMessage', () => {
  it('sanitises a backend detail string', () => {
    expect(
      errorMessage(
        { detail: 'analysis/voiceprints.json is missing; run embed_voices first' },
        'fallback',
      ),
    ).toBe('Voice analysis has not run yet. Run Embed voices or Analyze episode first.');
  });

  it('sanitises per-field messages', () => {
    expect(
      errorMessage(
        { fields: { voiceprint: "no voiceprint for cluster 'mic:host'; run embed_voices first" } },
        'fallback',
      ),
    ).toBe('Voice analysis has not run yet. Run Embed voices or Analyze episode first.');
  });

  it('keeps plain details and the fallback unchanged', () => {
    expect(errorMessage({ detail: 'job not found' }, 'fallback')).toBe('job not found');
    expect(errorMessage({}, 'fallback')).toBe('fallback');
    expect(errorMessage(null, 'fallback')).toBe('fallback');
  });
});
