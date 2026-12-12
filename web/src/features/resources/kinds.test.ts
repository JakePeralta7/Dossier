import { describe, expect, it } from 'vitest';
import { acceptHintForKind, kindLabel, resourceFacts } from './kinds';
import { makeResource } from '../../test/fixtures';

describe('kindLabel', () => {
  it('labels a known kind (representative)', () => {
    expect(kindLabel('font')).toBe('Font');
  });

  it('falls back to Resource instead of leaking the raw kind', () => {
    expect(kindLabel('mystery_kind')).toBe('Resource');
  });
});

describe('acceptHintForKind', () => {
  it('gives a friendly per-kind file list', () => {
    expect(acceptHintForKind('font')).toMatch(/TTF/);
    expect(acceptHintForKind('brand')).toMatch(/PNG/);
  });

  it('does not leak the raw accept string for unknown kinds', () => {
    expect(acceptHintForKind('mystery_kind')).toBe('Supported files only.');
  });
});

describe('resourceFacts', () => {
  it('spells out channel counts', () => {
    expect(resourceFacts(makeResource({ metadata: { channels: 1 } }))).toContain(
      '1 channel',
    );
    expect(resourceFacts(makeResource({ metadata: { channels: 2 } }))).toContain(
      '2 channels',
    );
  });
});
