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

/** The last cluster-split body a test wrote through the split endpoint. */
export interface SplitWrite {
  cluster: string;
  turn_ids: string[];
  new_cluster?: string;
}

export interface ReviewApiState {
  matches: MatchOverview[];
  writes: number;
  lastWrite: MatchWrite | null;
  splits: SplitWrite[];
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
    splits: [],
  };
  let liveTurns = [...turns];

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
        items: liveTurns,
        total: liveTurns.length,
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
      // Transport only: the stored row's score/margin/method are echoed back
      // and the person name resolves from the people this mock serves.
      // Scoring/name rules are owned by the backend identity tests.
      const row = state.matches.find((match) => match.cluster === body.cluster);
      const personName = body.person_id
        ? (people.find((person) => person.id === body.person_id)?.name ??
          (row?.person_id === body.person_id ? row.person_name : null))
        : null;
      state.matches = state.matches.map((match) =>
        match.cluster === body.cluster
          ? {
              ...match,
              match_id: match.match_id ?? 'match-1',
              person_id: body.person_id ?? null,
              person_name: personName,
              face_track_id: body.face_track_id ?? null,
              confirmed: body.confirmed,
            }
          : match,
      );
      return HttpResponse.json({
        id: 'match-1',
        episode_id: EPISODE_ID,
        cluster: body.cluster,
        person_id: body.person_id ?? null,
        face_track_id: body.face_track_id ?? null,
        score: row?.score ?? 0,
        margin: row?.margin ?? 0,
        method: row?.method ?? 'voice',
        confirmed: body.confirmed,
      });
    }),
    http.post('/api/episodes/:id/matches/:cluster/split', async ({ params, request }) => {
      const body = (await request.json()) as {
        turn_ids?: string[];
        new_cluster?: string;
      };
      const rawCluster = String(params.cluster);
      let source = rawCluster;
      try {
        source = decodeURIComponent(rawCluster);
      } catch {
        source = rawCluster;
      }
      const turnIds = body.turn_ids ?? [];
      // No service-guard mirroring here: split rejection behaviour is owned
      // by the backend tests (test_services.py) and the SplitDialog error
      // path test. This mock only moves turns and resolves the target name.
      const known = new Set([
        ...liveTurns.map((turn) => turn.cluster),
        ...state.matches.map((row) => row.cluster),
      ]);
      let target = body.new_cluster?.trim();
      if (!target) {
        let index = 1;
        while (known.has(`${source}:s${index}`)) index += 1;
        target = `${source}:s${index}`;
      }
      const selected = liveTurns.filter((turn) => turnIds.includes(turn.id));
      state.splits.push({ cluster: source, turn_ids: turnIds, new_cluster: body.new_cluster });
      const movedIds = new Set(turnIds);
      const movedDuration = selected.reduce(
        (sum, turn) => sum + Math.max(0, turn.end_s - turn.start_s),
        0,
      );
      liveTurns = liveTurns.map((turn) =>
        movedIds.has(turn.id) ? { ...turn, cluster: target } : turn,
      );
      state.matches = state.matches
        .map((row) =>
          row.cluster === source
            ? {
                ...row,
                turn_count: Math.max(0, row.turn_count - selected.length),
                duration_s: Math.max(0, row.duration_s - movedDuration),
              }
            : row,
        )
        .filter((row) => row.cluster !== source || row.turn_count > 0);
      state.matches = [
        ...state.matches,
        makeMatch({
          cluster: target,
          turn_count: selected.length,
          duration_s: movedDuration,
        }),
      ];
      return HttpResponse.json({ cluster: target, moved: selected.length });
    }),
  );

  return state;
}
