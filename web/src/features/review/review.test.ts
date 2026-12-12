import { describe, expect, it } from 'vitest';
import {
  buildSubjects,
  clearedSubject,
  clipRange,
  draftStatusFor,
  faceCandidates,
  isDraftDirty,
  latestVoiceprint,
  micSourceFor,
  missingEvidence,
  nextSelectedCluster,
  presenceBins,
  subjectCode,
  suggestionForCluster,
} from './review';
import {
  EPISODE_ID,
  makeClusterSuggestion,
  makeEpisode,
  makeIdentitySuggestions,
  makeMatch,
  makeSource,
  makeSubject,
  makeTrack,
  makeTurn,
  makeVoiceprint,
  PERSON_ID,
  FACE_ID,
} from '../../test/fixtures';

describe('subjectCode', () => {
  it('numbers subjects from one, padded to two digits', () => {
    expect(subjectCode(0)).toBe('SUBJECT 01');
    expect(subjectCode(9)).toBe('SUBJECT 10');
  });
});

describe('clearedSubject', () => {
  const cleared = makeSubject({
    confirmed: true,
    personId: PERSON_ID,
    faceTrackId: FACE_ID,
    voiceprint: true,
  });

  it('is true only when the match is confirmed with person, face and voice', () => {
    expect(clearedSubject(cleared)).toBe(true);
  });

  it.each([
    ['unconfirmed', { confirmed: false }],
    ['no person', { personId: null }],
    ['no face track', { faceTrackId: null }],
    ['no voiceprint', { voiceprint: false }],
  ])('is false with %s', (_label, overrides) => {
    expect(clearedSubject({ ...cleared, ...overrides })).toBe(false);
  });
});

describe('draftStatusFor', () => {
  const uncleared = makeSubject({ personId: PERSON_ID, confirmed: true, voiceprint: false });

  it('shows Unsaved changes when dirty, ahead of every other state', () => {
    expect(draftStatusFor(uncleared, PERSON_ID, true)).toEqual({
      label: 'Unsaved changes',
      variant: 'warning',
    });
  });

  it('shows Assigned when the draft is the confirmed filed person', () => {
    expect(draftStatusFor(uncleared, PERSON_ID, false)).toEqual({
      label: 'Assigned',
      variant: 'warning',
    });
  });

  it('shows Assigned (unconfirmed) for any other drafted person', () => {
    expect(draftStatusFor(uncleared, 'someone-else', false).label).toBe(
      'Assigned (unconfirmed)',
    );
    expect(
      draftStatusFor(makeSubject({ confirmed: false }), PERSON_ID, false).label,
    ).toBe('Assigned (unconfirmed)');
  });

  it('shows Unreviewed with no drafted person', () => {
    expect(draftStatusFor(makeSubject(), '', false)).toEqual({
      label: 'Unreviewed',
      variant: 'neutral',
    });
  });

  it('trims the draft person id before comparing', () => {
    expect(draftStatusFor(uncleared, `  ${PERSON_ID}  `, false).label).toBe('Assigned');
    expect(draftStatusFor(makeSubject(), '   ', false).label).toBe('Unreviewed');
  });

  it('shows Cleared for a fully evidenced confirmed subject', () => {
    const cleared = makeSubject({
      confirmed: true,
      personId: PERSON_ID,
      faceTrackId: FACE_ID,
      voiceprint: true,
    });
    expect(draftStatusFor(cleared, PERSON_ID, false)).toEqual({
      label: 'Cleared',
      variant: 'success',
    });
  });
});

describe('missingEvidence', () => {
  it('lists nothing for a cleared subject', () => {
    expect(
      missingEvidence(
        makeSubject({
          confirmed: true,
          personId: PERSON_ID,
          faceTrackId: FACE_ID,
          voiceprint: true,
        }),
      ),
    ).toEqual([]);
  });

  it('names every missing gate', () => {
    const missing = missingEvidence(makeSubject());
    expect(missing).toHaveLength(4);
    expect(missing.join(' ')).toMatch(/match/);
    expect(missing.join(' ')).toMatch(/person/);
    expect(missing.join(' ')).toMatch(/face/);
    expect(missing.join(' ')).toMatch(/voiceprint/);
  });

  it('distinguishes an unconfirmed match from no match at all', () => {
    const unconfirmed = makeSubject({
      personId: PERSON_ID,
      faceTrackId: FACE_ID,
      voiceprint: true,
    });
    expect(missingEvidence(unconfirmed)).toEqual(['an unconfirmed match']);
  });

  it('reports only the missing evidence on an otherwise complete match', () => {
    const subject = makeSubject({
      confirmed: true,
      personId: PERSON_ID,
      faceTrackId: null,
      voiceprint: false,
    });
    expect(missingEvidence(subject)).toEqual(['no face track', 'no voiceprint']);
  });
});

describe('buildSubjects', () => {
  it('orders by first turn start and numbers the rows', () => {
    const subjects = buildSubjects({
      episode: makeEpisode(),
      matches: [],
      tracks: [],
      turns: [
        makeTurn({ id: 'late', cluster: 'B', start_s: 20, end_s: 25 }),
        makeTurn({ id: 'early', cluster: 'A', start_s: 5, end_s: 9 }),
        makeTurn({ id: 'middle', cluster: 'C', start_s: 10, end_s: 12 }),
      ],
    });
    expect(subjects.map((subject) => subject.cluster)).toEqual(['A', 'C', 'B']);
    expect(subjects.map((subject) => subject.code)).toEqual([
      'SUBJECT 01',
      'SUBJECT 02',
      'SUBJECT 03',
    ]);
  });

  it('puts clusters without turns last, ordered by cluster name', () => {
    const subjects = buildSubjects({
      episode: makeEpisode(),
      matches: [
        makeMatch({ cluster: 'zulu' }),
        makeMatch({ cluster: 'alpha' }),
      ],
      tracks: [],
      turns: [makeTurn({ cluster: 'speaker', start_s: 1, end_s: 2 })],
    });
    expect(subjects.map((subject) => subject.cluster)).toEqual([
      'speaker',
      'alpha',
      'zulu',
    ]);
  });

  it('sums airtime and keeps the first and last heard bounds', () => {
    const [subject] = buildSubjects({
      episode: makeEpisode(),
      matches: [],
      tracks: [],
      turns: [
        makeTurn({ id: 't2', start_s: 30, end_s: 40 }),
        makeTurn({ id: 't1', start_s: 10, end_s: 15 }),
      ],
    });
    expect(subject.durationS).toBe(15);
    expect(subject.firstS).toBe(10);
    expect(subject.lastS).toBe(40);
    expect(subject.turnCount).toBe(2);
    expect(subject.turns.map((turn) => turn.id)).toEqual(['t1', 't2']);
  });

  it('carries the match and mic source onto the subject', () => {
    const [subject] = buildSubjects({
      episode: makeEpisode({
        sources: [makeSource({ id: 'mic-1', kind: 'mic', key: 'host' })],
      }),
      matches: [
        makeMatch({
          cluster: 'mic:host',
          person_id: PERSON_ID,
          person_name: 'Moran',
          face_track_id: FACE_ID,
          confirmed: true,
          voiceprint: true,
        }),
      ],
      tracks: [],
      turns: [],
    });
    expect(subject.personId).toBe(PERSON_ID);
    expect(subject.personName).toBe('Moran');
    expect(subject.micSourceId).toBe('mic-1');
    expect(subject.suggested).toBe(false);
  });

  it('marks an unconfirmed person suggestion as suggested', () => {
    const [subject] = buildSubjects({
      episode: makeEpisode(),
      matches: [makeMatch({ person_id: PERSON_ID, confirmed: false })],
      tracks: [],
      turns: [],
    });
    expect(subject.suggested).toBe(true);
  });
});

describe('nextSelectedCluster', () => {
  const cleared = makeSubject({
    cluster: 'a',
    confirmed: true,
    personId: PERSON_ID,
    faceTrackId: FACE_ID,
    voiceprint: true,
  });
  const openB = makeSubject({ cluster: 'b' });
  const openC = makeSubject({ cluster: 'c' });

  it('defaults to the first uncleared subject', () => {
    expect(nextSelectedCluster([cleared, openB, openC], null)).toBe('b');
  });

  it('keeps the current selection when it still exists', () => {
    expect(nextSelectedCluster([cleared, openB, openC], 'c')).toBe('c');
  });

  it('falls back to the first uncleared subject when the current one is gone', () => {
    expect(nextSelectedCluster([cleared, openB, openC], 'gone')).toBe('b');
  });

  it('rotates to the next uncleared subject after a write', () => {
    expect(nextSelectedCluster([cleared, openB, openC], 'b', 'b')).toBe('c');
    expect(nextSelectedCluster([cleared, openB, openC], 'c', 'c')).toBe('b');
  });

  it('falls back to the written cluster when everything is cleared', () => {
    expect(nextSelectedCluster([cleared], null, 'a')).toBe('a');
  });

  it('returns null for an empty queue', () => {
    expect(nextSelectedCluster([], null)).toBeNull();
  });
});

describe('isDraftDirty', () => {
  it('is clean when the draft equals the filed match', () => {
    const subject = makeSubject({ personId: PERSON_ID, faceTrackId: FACE_ID });
    expect(
      isDraftDirty(subject, { personId: PERSON_ID, faceTrackId: FACE_ID }),
    ).toBe(false);
  });

  it('treats empty drafts and null fields as equal', () => {
    expect(isDraftDirty(makeSubject(), { personId: '', faceTrackId: '' })).toBe(
      false,
    );
  });

  it('is dirty when either side differs', () => {
    const subject = makeSubject({ personId: PERSON_ID, faceTrackId: FACE_ID });
    expect(isDraftDirty(subject, { personId: '', faceTrackId: FACE_ID })).toBe(true);
    expect(isDraftDirty(subject, { personId: PERSON_ID, faceTrackId: '' })).toBe(true);
  });
});

describe('latestVoiceprint', () => {
  it('returns null without prints', () => {
    expect(latestVoiceprint([], EPISODE_ID)).toBeNull();
  });

  it('flags the newest print as current only when it is from this episode', () => {
    const older = makeVoiceprint({
      id: 'old',
      created_at: '2025-01-01T00:00:00Z',
      episode_id: EPISODE_ID,
    });
    const newerElsewhere = makeVoiceprint({
      id: 'new',
      created_at: '2026-01-01T00:00:00Z',
      episode_id: 'another-episode',
    });
    expect(latestVoiceprint([older, newerElsewhere], EPISODE_ID)).toEqual({
      print: newerElsewhere,
      current: false,
    });
    const newerHere = makeVoiceprint({
      id: 'here',
      created_at: '2026-02-01T00:00:00Z',
      episode_id: EPISODE_ID,
    });
    expect(latestVoiceprint([older, newerElsewhere, newerHere], EPISODE_ID)).toEqual({
      print: newerHere,
      current: true,
    });
  });

  it('treats unparseable dates as oldest', () => {
    const invalid = makeVoiceprint({ id: 'invalid', created_at: 'not a date' });
    const valid = makeVoiceprint({
      id: 'valid',
      created_at: '2026-01-01T00:00:00Z',
    });
    expect(latestVoiceprint([invalid, valid], EPISODE_ID)?.print.id).toBe('valid');
  });
});

describe('faceCandidates', () => {
  it('keeps the best track per face cluster, sorted by quality', () => {
    const candidates = faceCandidates(
      [
        makeTrack({ id: 'low', cluster: 'F1', quality: 0.2 }),
        makeTrack({ id: 'best', cluster: 'F1', quality: 0.9 }),
        makeTrack({ id: 'other', cluster: 'F2', quality: 0.5, source_id: 'cam-2' }),
      ],
      [makeSource({ id: 'cam-2', key: 'cam2' })],
    );
    expect(candidates.map((candidate) => candidate.trackId)).toEqual([
      'best',
      'other',
    ]);
    expect(candidates[1].angleKey).toBe('cam2');
  });

  it('falls back to Unknown camera when the angle is unknown', () => {
    const [candidate] = faceCandidates(
      [makeTrack({ id: 't', source_id: 'missing-source' })],
      [],
    );
    expect(candidate.angleKey).toBe('Unknown camera');
  });
});

describe('presenceBins', () => {
  it('fills the bins covered by a turn', () => {
    const bins = presenceBins([makeTurn({ start_s: 0, end_s: 5 })], 10, 10);
    expect(bins).toHaveLength(10);
    expect(bins.slice(0, 5)).toEqual([1, 1, 1, 1, 1]);
    expect(bins.slice(5)).toEqual([0, 0, 0, 0, 0]);
  });

  it('never exceeds full coverage when turns overlap', () => {
    const bins = presenceBins(
      [
        makeTurn({ id: 'a', start_s: 0, end_s: 8 }),
        makeTurn({ id: 'b', start_s: 2, end_s: 9 }),
      ],
      10,
      10,
    );
    expect(Math.max(...bins)).toBeLessThanOrEqual(1);
  });

  it('clips turns to the episode', () => {
    const bins = presenceBins([makeTurn({ start_s: -5, end_s: 30 })], 10, 5);
    expect(bins).toEqual([1, 1, 1, 1, 1]);
  });

  it('returns zeroed bins for an unknown duration and none for bad bin counts', () => {
    expect(presenceBins([makeTurn()], 0, 4)).toEqual([0, 0, 0, 0]);
    expect(presenceBins([makeTurn()], 10, 0)).toEqual([]);
    expect(presenceBins([makeTurn()], 10, Number.NaN)).toEqual([]);
  });
});

describe('clipRange', () => {
  it('returns null without turns', () => {
    expect(clipRange([])).toBeNull();
  });

  it('picks the longest turn and caps the window', () => {
    expect(
      clipRange(
        [
          makeTurn({ id: 'short', start_s: 0, end_s: 2 }),
          makeTurn({ id: 'long', start_s: 10, end_s: 40 }),
        ],
        12,
      ),
    ).toEqual({ startS: 10, endS: 22 });
  });

  it('clamps a negative start and an end before the start', () => {
    expect(clipRange([makeTurn({ start_s: -3, end_s: -1 })], 12)).toEqual({
      startS: 0,
      endS: 0,
    });
  });
});

describe('micSourceFor', () => {
  const sources = [
    makeSource({ id: 'mic-1', kind: 'mic', key: 'host' }),
    makeSource({ id: 'cam-1', kind: 'camera', key: 'host' }),
  ];

  it('matches a mic:<key> cluster to its mic source', () => {
    expect(micSourceFor(sources, 'mic:host')?.id).toBe('mic-1');
  });

  it('ignores non-mic clusters and unknown keys', () => {
    expect(micSourceFor(sources, 'SPEAKER_00')).toBeNull();
    expect(micSourceFor(sources, 'mic:guest')).toBeNull();
  });
});

describe('suggestionForCluster', () => {
  const suggestions = makeIdentitySuggestions({
    clusters: [
      makeClusterSuggestion({ cluster: 'SPEAKER_01' }),
      makeClusterSuggestion({
        cluster: 'SPEAKER_02',
        voice_candidates: [],
        face_suggestions: [],
      }),
    ],
  });

  it('returns the matching cluster suggestion by exact speaker cluster', () => {
    expect(suggestionForCluster(suggestions, 'SPEAKER_01')?.cluster).toBe(
      'SPEAKER_01',
    );
  });

  it('returns null for an unknown cluster', () => {
    expect(suggestionForCluster(suggestions, 'SPEAKER_99')).toBeNull();
  });

  it('does not key face suggestions by their detection cluster', () => {
    // The nested face suggestion's `cluster` is a face cluster like `FACE_00`,
    // never a speaker cluster, so it can never satisfy this lookup.
    expect(suggestionForCluster(suggestions, 'FACE_00')).toBeNull();
  });

  it('tolerates a missing payload', () => {
    expect(suggestionForCluster(null, 'SPEAKER_01')).toBeNull();
  });
});
