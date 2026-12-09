import { http, HttpResponse } from 'msw';
import type {
  IdentitySuggestions,
  MatchOverview,
  Person,
  SpeakerTurn,
} from '../api/types';
import { server } from './server';
import {
  EPISODE_ID,
  FACE_ID,
  makeEpisode,
  makeIdentitySuggestions,
  makeJob,
  makeMatch,
  makePerson,
  makeShow,
  makeSource,
  makeTrack,
  makeTurn,
  makeVoiceprint,
  PERSON_ID,
} from './fixtures';

/** A match that is fully evidenced but not yet confirmed. */
export const CLEARED_MATCH: MatchOverview = makeMatch({
  cluster: 'SPEAKER_01',
  match_id: 'match-1',
  person_id: PERSON_ID,
  person_name: 'Moran',
  face_track_id: FACE_ID,
  score: 0.9,
  margin: 0.2,
  method: 'voice',
  confirmed: false,
  turn_count: 1,
  duration_s: 10,
  voiceprint: true,
});

/** The last match body a test wrote through `POST /api/episodes/:id/match`. */
export interface MatchWrite {
  cluster: string;
  person_id: string | null;
  face_track_id: string | null;
  confirmed: boolean;
}

export interface ReviewApiState {
  matches: MatchOverview[];
  writes: number;
  lastWrite: MatchWrite | null;
}

/**
 * Serve every endpoint MappingPage touches. `writeDelayMs` keeps the match
 * write in flight so a second click lands while the save guard is busy.
 */
export function serveReviewApi({
  matches,
  turns = [
    makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
    makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
  ],
  writeDelayMs = 0,
  people = [makePerson()],
  suggestions = makeIdentitySuggestions({ clusters: [], skipped: [] }),
}: {
  matches: MatchOverview[];
  turns?: SpeakerTurn[];
  writeDelayMs?: number;
  people?: Person[];
  suggestions?: IdentitySuggestions;
}): ReviewApiState {
  const state: ReviewApiState = {
    matches: [...matches],
    writes: 0,
    lastWrite: null,
  };

  server.use(
    http.get('/api/episodes/:id', () =>
      HttpResponse.json(
        makeEpisode({
          sources: [makeSource({ id: 'source-mic', kind: 'mic', key: 'host' })],
        }),
      ),
    ),
    http.get('/api/shows/:id', () => HttpResponse.json(makeShow())),
    http.get('/api/episodes/:id/matches', () =>
      HttpResponse.json(state.matches),
    ),
    http.get('/api/episodes/:id/matches/suggestions', () =>
      HttpResponse.json(suggestions),
    ),
    http.get('/api/people', () =>
      HttpResponse.json({
        items: people,
        total: people.length,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get('/api/episodes/:id/tracks', () =>
      HttpResponse.json({
        items: [makeTrack()],
        total: 1,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get('/api/episodes/:id/turns', () =>
      HttpResponse.json({
        items: turns,
        total: turns.length,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get('/api/jobs', () =>
      HttpResponse.json({ items: [makeJob()], total: 1, limit: 100, offset: 0 }),
    ),
    http.get('/api/people/:id/voiceprints', () =>
      HttpResponse.json([makeVoiceprint()]),
    ),
    http.post('/api/episodes/:id/match', async ({ request }) => {
      state.writes += 1;
      const body = (await request.json()) as {
        cluster: string;
        person_id?: string | null;
        face_track_id?: string | null;
        confirmed: boolean;
      };
      state.lastWrite = {
        cluster: body.cluster,
        person_id: body.person_id ?? null,
        face_track_id: body.face_track_id ?? null,
        confirmed: body.confirmed,
      };
      if (writeDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, writeDelayMs));
      }
      state.matches = state.matches.map((row) =>
        row.cluster === body.cluster
          ? {
              ...row,
              match_id: row.match_id ?? 'match-1',
              person_id: body.person_id ?? null,
              person_name: body.person_id ? 'Moran' : null,
              face_track_id: body.face_track_id ?? null,
              confirmed: body.confirmed,
            }
          : row,
      );
      return HttpResponse.json({
        id: 'match-1',
        episode_id: EPISODE_ID,
        cluster: body.cluster,
        person_id: body.person_id ?? null,
        face_track_id: body.face_track_id ?? null,
        score: 0.9,
        margin: 0.2,
        method: 'voice',
        confirmed: body.confirmed,
      });
    }),
  );

  return state;
}
