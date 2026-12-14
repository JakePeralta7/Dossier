import { HttpResponse, http } from "msw";
import type {
  CarryoverPreview,
  FaceCluster,
  FaceClusters,
  FaceTrack,
  IdentitySuggestions,
  MatchOverview,
  Person,
  Source,
  SpeakerTurn,
} from "../api/types";
import {
  EPISODE_ID,
  FACE_ID,
  makeCarryoverPreview,
  makeEpisode,
  makeFaceCluster,
  makeFaceClusters,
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
} from "./fixtures";
import { server } from "./server";

/** A match that is fully evidenced but not yet confirmed. */
export const CLEARED_MATCH: MatchOverview = makeMatch({
  cluster: "SPEAKER_01",
  match_id: "match-1",
  person_id: PERSON_ID,
  person_name: "Moran",
  face_track_id: FACE_ID,
  score: 0.9,
  margin: 0.2,
  method: "voice",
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

/** The last carry-over confirm body a test wrote through the confirm endpoint. */
export interface CarryoverWrite {
  attested: boolean;
  selections: Array<{ cluster: string; person_id: string }>;
}

/** The last face-cluster assignment a test wrote through the assign endpoint. */
export interface FaceAssignWrite {
  key: string;
  person_id: string | null;
  confirmed: boolean;
}

export interface ReviewApiState {
  matches: MatchOverview[];
  writes: number;
  lastWrite: MatchWrite | null;
  splits: SplitWrite[];
  faceAssigns: FaceAssignWrite[];
  faceMerges: Array<{ from_key: string; into_key: string }>;
  faceSplits: Array<{ cluster_key: string; track_ids: string[] }>;
  faceExcludes: Array<{ track_id: string; excluded: boolean }>;
  faceFits: number;
  faceAutoAssignRuns: number;
  carryoverWrites: CarryoverWrite[];
}

function decodeParam(value: string | readonly string[] | undefined): string {
  const raw = Array.isArray(value) ? (value[0] ?? "") : (value ?? "");
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

/**
 * Serve every endpoint MappingPage touches. `writeDelayMs` keeps the match
 * write in flight so a second click lands while the save guard is busy.
 */
export function serveReviewApi({
  matches,
  turns = [
    makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 }),
    makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 }),
  ],
  writeDelayMs = 0,
  people = [makePerson()],
  suggestions = makeIdentitySuggestions({ clusters: [], skipped: [] }),
  tracks = [makeTrack()],
  sources = [makeSource({ id: "source-mic", kind: "mic", key: "host" })],
  faceClusters,
  faceMergeDelayMs = 0,
  faceAutoAssignEnabled = true,
  carryoverPreview = makeCarryoverPreview({ rows: [] }),
}: {
  matches: MatchOverview[];
  turns?: SpeakerTurn[];
  writeDelayMs?: number;
  people?: Person[];
  suggestions?: IdentitySuggestions;
  tracks?: FaceTrack[];
  sources?: Source[];
  faceClusters?: FaceClusters;
  carryoverPreview?: CarryoverPreview;
  /** Keeps a face-merge write in flight so tests can act during it. */
  faceMergeDelayMs?: number;
  faceAutoAssignEnabled?: boolean;
}): ReviewApiState {
  const state: ReviewApiState = {
    matches: [...matches],
    writes: 0,
    lastWrite: null,
    splits: [],
    faceAssigns: [],
    faceMerges: [],
    faceSplits: [],
    faceExcludes: [],
    faceFits: 0,
    faceAutoAssignRuns: 0,
    carryoverWrites: [],
  };
  let liveCarryoverPreview: CarryoverPreview = {
    ...carryoverPreview,
    rows: [...carryoverPreview.rows],
  };
  let liveTurns = [...turns];
  const liveTracks = [...tracks];

  // Face-cluster mock state: grouped from the fixture tracks by their
  // detection cluster, unless a test served an explicit overview.
  // Assign/merge/split/exclude mutate this state, and keys are renumbered
  // `fc1..fcN` by group order on every overview/response — mirroring the
  // backend, which recomputes keys from the canonical grouping per read
  // (app/services/matches.py `_face_grouping`), so a key retained across a
  // grouping change can point at a different cluster.
  const sourceKeyById = new Map(sources.map((source) => [source.id, source.key]));
  const sourceKeysFor = (trackIds: string[]): string[] => {
    const keys: string[] = [];
    for (const trackId of trackIds) {
      const track = liveTracks.find((item) => item.id === trackId);
      const key = track
        ? (sourceKeyById.get(track.source_id) ?? "Unknown camera")
        : "Unknown camera";
      if (!keys.includes(key)) keys.push(key);
    }
    return keys;
  };
  const representativeFor = (trackIds: string[]): string => {
    let best: FaceTrack | undefined;
    for (const trackId of trackIds) {
      const track = liveTracks.find((item) => item.id === trackId);
      if (track && (!best || track.quality > best.quality)) best = track;
    }
    return best?.id ?? trackIds[0] ?? "";
  };
  const groupedDefaults = (): FaceCluster[] => {
    const byDetection = new Map<string, string[]>();
    for (const track of liveTracks) {
      const bucket = byDetection.get(track.cluster);
      if (bucket) bucket.push(track.id);
      else byDetection.set(track.cluster, [track.id]);
    }
    return [...byDetection.values()].map((trackIds, index) =>
      makeFaceCluster({
        key: `fc${index + 1}`,
        track_ids: [...trackIds],
        representative_track_id: representativeFor(trackIds),
        source_keys: sourceKeysFor(trackIds),
      }),
    );
  };
  const seeded = faceClusters ?? makeFaceClusters({ clusters: groupedDefaults() });
  let liveClusters: FaceCluster[] = seeded.clusters.map((cluster) => ({
    ...cluster,
    track_ids: [...cluster.track_ids],
    source_keys: [...cluster.source_keys],
  }));
  const liveSuggestions = [...seeded.suggestions];
  const liveConflicts = seeded.conflicts.map((conflict) => ({
    track_ids: [...conflict.track_ids],
  }));
  let excludedTrackIds: string[] = [...seeded.excluded_track_ids];
  // Home cluster by object identity (keys renumber, objects don't).
  const originalClusterByTrack = new Map<string, FaceCluster>();
  for (const cluster of liveClusters) {
    for (const trackId of cluster.track_ids) originalClusterByTrack.set(trackId, cluster);
  }
  const renumberClusters = (): void => {
    liveClusters.forEach((cluster, index) => {
      cluster.key = `fc${index + 1}`;
    });
  };
  const faceOverview = (): FaceClusters => {
    renumberClusters();
    return {
      clusters: liveClusters.map((cluster) => ({
        ...cluster,
        track_ids: [...cluster.track_ids],
        source_keys: [...cluster.source_keys],
      })),
      suggestions: liveSuggestions,
      conflicts: liveConflicts,
      excluded_track_ids: [...excludedTrackIds],
    };
  };
  const personNameFor = (personId: string | null): string | null =>
    personId ? (people.find((person) => person.id === personId)?.name ?? null) : null;
  const nextFreeKey = (): string => {
    let index = 1;
    while (liveClusters.some((cluster) => cluster.key === `fc${index}`)) index += 1;
    return `fc${index}`;
  };

  server.use(
    http.get("/api/episodes/:id", () => HttpResponse.json(makeEpisode({ sources }))),
    http.get("/api/shows/:id", () => HttpResponse.json(makeShow())),
    http.get("/api/episodes/:id/matches", () => HttpResponse.json(state.matches)),
    http.get("/api/episodes/:id/matches/suggestions", () => HttpResponse.json(suggestions)),
    http.get("/api/episodes/:id/matches/carryover-preview", () =>
      HttpResponse.json(liveCarryoverPreview),
    ),
    http.post("/api/episodes/:id/matches/carryover-confirm", async ({ request }) => {
      const body = (await request.json()) as {
        attested: boolean;
        selections: Array<{ cluster: string; person_id: string }>;
      };
      state.carryoverWrites.push({ attested: body.attested, selections: body.selections });
      const templateEpisodeId = liveCarryoverPreview.template_episode_id ?? "template-episode";
      const confirmedClusters = new Set(body.selections.map((item) => item.cluster));
      const matches = body.selections.map((item) => {
        const existing = state.matches.find((match) => match.cluster === item.cluster);
        return {
          id: existing?.match_id ?? "match-1",
          episode_id: EPISODE_ID,
          cluster: item.cluster,
          person_id: item.person_id,
          face_track_id: existing?.face_track_id ?? null,
          score: 1,
          margin: 1,
          method: "carryover:" + templateEpisodeId,
          confirmed: true,
        };
      });
      state.matches = state.matches.map((match) =>
        confirmedClusters.has(match.cluster)
          ? {
              ...match,
              person_id:
                body.selections.find((item) => item.cluster === match.cluster)?.person_id ??
                match.person_id,
              person_name: personNameFor(
                body.selections.find((item) => item.cluster === match.cluster)?.person_id ?? null,
              ),
              confirmed: true,
              method: "carryover:" + templateEpisodeId,
            }
          : match,
      );
      liveCarryoverPreview = {
        ...liveCarryoverPreview,
        rows: liveCarryoverPreview.rows.filter((row) => !confirmedClusters.has(row.cluster)),
      };
      return HttpResponse.json({
        episode_id: EPISODE_ID,
        template_episode_id: templateEpisodeId,
        matches,
      });
    }),
    http.get("/api/people", () =>
      HttpResponse.json({
        items: people,
        total: people.length,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get("/api/episodes/:id/tracks", () =>
      HttpResponse.json({
        items: liveTracks,
        total: liveTracks.length,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get("/api/episodes/:id/face-clusters", () => HttpResponse.json(faceOverview())),
    http.post("/api/episodes/:id/face-clusters/merge", async ({ request }) => {
      const body = (await request.json()) as { from_key: string; into_key: string };
      state.faceMerges.push({ from_key: body.from_key, into_key: body.into_key });
      if (faceMergeDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, faceMergeDelayMs));
      }
      const from = liveClusters.find((cluster) => cluster.key === body.from_key);
      const into = liveClusters.find((cluster) => cluster.key === body.into_key);
      if (!from || !into) {
        return HttpResponse.json(
          { code: "NotFound", detail: "face cluster does not exist" },
          { status: 404 },
        );
      }
      const mergedIds = [
        ...into.track_ids,
        ...from.track_ids.filter((id) => !into.track_ids.includes(id)),
      ];
      const samePerson =
        from.person_id && into.person_id ? from.person_id === into.person_id : true;
      const personId = samePerson ? (into.person_id ?? from.person_id ?? null) : null;
      into.track_ids = mergedIds;
      into.source_keys = sourceKeysFor(mergedIds);
      into.representative_track_id = representativeFor(mergedIds);
      into.person_id = personId;
      into.person_name = personNameFor(personId);
      into.mixed = !samePerson;
      into.confirmed =
        personId !== null &&
        (!from.person_id || from.confirmed) &&
        (!into.person_id || into.confirmed);
      liveClusters = liveClusters.filter((cluster) => cluster.key !== from.key);
      renumberClusters();
      return HttpResponse.json({
        ...into,
        track_ids: [...into.track_ids],
        source_keys: [...into.source_keys],
      });
    }),
    http.post("/api/episodes/:id/face-clusters/split", async ({ request }) => {
      const body = (await request.json()) as { cluster_key: string; track_ids: string[] };
      state.faceSplits.push({ cluster_key: body.cluster_key, track_ids: body.track_ids });
      const source = liveClusters.find((cluster) => cluster.key === body.cluster_key);
      if (!source) {
        return HttpResponse.json(
          { code: "NotFound", detail: "face cluster does not exist" },
          { status: 404 },
        );
      }
      const moved = source.track_ids.filter((id) => body.track_ids.includes(id));
      source.track_ids = source.track_ids.filter((id) => !moved.includes(id));
      source.source_keys = sourceKeysFor(source.track_ids);
      if (source.track_ids.length > 0) {
        source.representative_track_id = representativeFor(source.track_ids);
      }
      const created = makeFaceCluster({
        key: nextFreeKey(),
        track_ids: [...moved],
        representative_track_id: representativeFor(moved),
        source_keys: sourceKeysFor(moved),
      });
      liveClusters = [...liveClusters.filter((cluster) => cluster.track_ids.length > 0), created];
      renumberClusters();
      return HttpResponse.json({
        ...created,
        track_ids: [...created.track_ids],
        source_keys: [...created.source_keys],
      });
    }),
    http.post("/api/episodes/:id/face-clusters/auto-assign/fit", () => {
      state.faceFits += 1;
      return HttpResponse.json({
        episode_id: EPISODE_ID,
        face_floor: 0.63,
        face_margin: 0.14,
        model_id: "11111111-1111-4111-8111-111111111111",
        genuine_n: 3,
        genuine_distinct_n: 1,
        impostor_n: 2,
        fit_precision: 1,
        fit_recall: 1,
        separable: true,
        preliminary: true,
        enabled: faceAutoAssignEnabled,
        caveat:
          "preliminary same-episode fit; precision unmeasured until an independent golden check",
      });
    }),
    http.post("/api/episodes/:id/face-clusters/auto-assign", () => {
      state.faceAutoAssignRuns += 1;
      return HttpResponse.json({
        episode_id: EPISODE_ID,
        enabled: faceAutoAssignEnabled,
        floor: 0.63,
        margin: 0.14,
        threshold_source: "test",
        results: [],
      });
    }),
    http.post("/api/episodes/:id/face-clusters/:clusterKey/assign", async ({ params, request }) => {
      const key = decodeParam(params.clusterKey);
      const body = (await request.json()) as { person_id?: string | null; confirmed: boolean };
      const personId = body.person_id ?? null;
      state.faceAssigns.push({ key, person_id: personId, confirmed: body.confirmed });
      const cluster = liveClusters.find((item) => item.key === key);
      if (!cluster) {
        return HttpResponse.json(
          { code: "NotFound", detail: "face cluster does not exist" },
          { status: 404 },
        );
      }
      cluster.person_id = personId;
      cluster.person_name = personNameFor(personId);
      cluster.confirmed = personId !== null && body.confirmed;
      cluster.mixed = false;
      renumberClusters();
      return HttpResponse.json({
        ...cluster,
        track_ids: [...cluster.track_ids],
        source_keys: [...cluster.source_keys],
      });
    }),
    http.post("/api/episodes/:id/face-tracks/:trackId/exclude", async ({ params, request }) => {
      const trackId = decodeParam(params.trackId);
      const body = (await request.json()) as { excluded: boolean };
      state.faceExcludes.push({ track_id: trackId, excluded: body.excluded });
      if (body.excluded) {
        if (!excludedTrackIds.includes(trackId)) excludedTrackIds = [...excludedTrackIds, trackId];
        const containing = liveClusters.find((cluster) => cluster.track_ids.includes(trackId));
        if (containing) {
          containing.track_ids = containing.track_ids.filter((id) => id !== trackId);
          containing.source_keys = sourceKeysFor(containing.track_ids);
          if (containing.representative_track_id === trackId) {
            containing.representative_track_id = representativeFor(containing.track_ids);
          }
        }
        liveClusters = liveClusters.filter((cluster) => cluster.track_ids.length > 0);
      } else {
        excludedTrackIds = excludedTrackIds.filter((id) => id !== trackId);
        const original = originalClusterByTrack.get(trackId);
        const home = original && liveClusters.includes(original) ? original : undefined;
        if (home) {
          if (!home.track_ids.includes(trackId)) home.track_ids = [...home.track_ids, trackId];
          home.source_keys = sourceKeysFor(home.track_ids);
          home.representative_track_id = representativeFor(home.track_ids);
        } else {
          liveClusters = [
            ...liveClusters,
            makeFaceCluster({
              key: nextFreeKey(),
              track_ids: [trackId],
              representative_track_id: trackId,
              source_keys: sourceKeysFor([trackId]),
            }),
          ];
        }
      }
      return HttpResponse.json(faceOverview());
    }),
    http.get("/api/episodes/:id/unattributed-turns", () =>
      HttpResponse.json({ items: [], total: 0, limit: 500, offset: 0 }),
    ),
    http.get("/api/episodes/:id/turns", () =>
      HttpResponse.json({
        items: liveTurns,
        total: liveTurns.length,
        limit: 500,
        offset: 0,
      }),
    ),
    http.get("/api/jobs", () =>
      HttpResponse.json({ items: [makeJob()], total: 1, limit: 100, offset: 0 }),
    ),
    http.get("/api/people/:id/voiceprints", () => HttpResponse.json([makeVoiceprint()])),
    http.post("/api/people/:id/enroll", async ({ params }) => {
      const personId = decodeParam(params.id);
      state.matches = state.matches.map((row) =>
        row.person_id === personId ? { ...row, voiceprint: true } : row,
      );
      return HttpResponse.json(makeVoiceprint({ episode_id: EPISODE_ID }));
    }),
    http.post("/api/people", async ({ request }) => {
      const body = (await request.json()) as { name?: string; role?: string };
      return HttpResponse.json(
        makePerson({
          id: "99999999-9999-4999-8999-999999999999",
          name: body.name ?? "New person",
          role: body.role ?? "",
        }),
      );
    }),
    http.post("/api/episodes/:id/match", async ({ request }) => {
      state.writes += 1;
      const body = (await request.json()) as {
        cluster: string;
        person_id?: string | null;
        face_track_id?: string | null;
        confirmed: boolean;
      };
      const writtenFaceTrackId = body.face_track_id ? body.face_track_id : null;
      state.lastWrite = {
        cluster: body.cluster,
        person_id: body.person_id ?? null,
        face_track_id: writtenFaceTrackId,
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
              match_id: match.match_id ?? "match-1",
              person_id: body.person_id ?? null,
              person_name: personName,
              face_track_id: writtenFaceTrackId,
              face:
                writtenFaceTrackId !== null ||
                (body.person_id !== null &&
                  body.person_id !== undefined &&
                  liveClusters.some(
                    (cluster) => cluster.confirmed && cluster.person_id === body.person_id,
                  )),
              confirmed: body.confirmed,
            }
          : match,
      );
      return HttpResponse.json({
        id: "match-1",
        episode_id: EPISODE_ID,
        cluster: body.cluster,
        person_id: body.person_id ?? null,
        face_track_id: writtenFaceTrackId,
        score: row?.score ?? 0,
        margin: row?.margin ?? 0,
        method: row?.method ?? "voice",
        confirmed: body.confirmed,
      });
    }),
    http.post("/api/episodes/:id/matches/:cluster/split", async ({ params, request }) => {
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
