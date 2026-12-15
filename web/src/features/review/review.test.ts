import { describe, expect, it } from "vitest";
import {
  EPISODE_ID,
  FACE_ID,
  makeClusterSuggestion,
  makeEpisode,
  makeFaceCluster,
  makeIdentitySuggestions,
  makeMatch,
  makePerson,
  makeSource,
  makeSubject,
  makeTrack,
  makeTurn,
  makeVoiceprint,
  PERSON_ID,
} from "../../test/fixtures";
import {
  buildSubjects,
  clearedSubject,
  clipRange,
  draftPersonHasFace,
  draftStatusFor,
  faceAssignmentMethodLabel,
  faceCandidates,
  faceClusterLabel,
  faceClusterStatus,
  isDraftDirty,
  latestVoiceprint,
  matchMethodLabel,
  matchStrengthLabel,
  micPrefillPersonId,
  micSourceFor,
  missingEvidence,
  nextSelectedCluster,
  normalizeMicKey,
  personsWithFaceEvidence,
  presenceBins,
  resolveFaceSelection,
  subjectCode,
  subjectHasFace,
  suggestionForCluster,
} from "./review";

describe("subjectCode", () => {
  it("numbers subjects from one, padded to two digits", () => {
    expect(subjectCode(0)).toBe("SUBJECT 01");
    expect(subjectCode(9)).toBe("SUBJECT 10");
  });
});

describe("clearedSubject", () => {
  const cleared = makeSubject({
    confirmed: true,
    personId: PERSON_ID,
    faceTrackId: FACE_ID,
    face: true,
    voiceprint: true,
  });

  it("is true only when the match is confirmed with person, face and voice", () => {
    expect(clearedSubject(cleared)).toBe(true);
  });

  it.each([
    ["unconfirmed", { confirmed: false }],
    ["no person", { personId: null }],
    ["no face", { face: false }],
    ["no voiceprint", { voiceprint: false }],
  ])("is false with %s", (_label, overrides) => {
    expect(clearedSubject({ ...cleared, ...overrides })).toBe(false);
  });

  it("is true with face evidence but no legacy face track", () => {
    expect(
      clearedSubject({
        ...cleared,
        face: true,
        faceTrackId: null,
      }),
    ).toBe(true);
  });

  it("trusts the backend face flag over a stale legacy face track", () => {
    // face=false with a faceTrackId set is an excluded legacy track: the
    // backend already judged it, so it must not re-admit the subject.
    const excludedLegacy = { ...cleared, face: false };
    expect(subjectHasFace(cleared)).toBe(true);
    expect(subjectHasFace({ ...cleared, faceTrackId: null })).toBe(true);
    expect(subjectHasFace(excludedLegacy)).toBe(false);
    expect(clearedSubject(excludedLegacy)).toBe(false);
    expect(personsWithFaceEvidence([excludedLegacy])).toEqual(new Set());
  });
});

describe("draftStatusFor", () => {
  const uncleared = makeSubject({ personId: PERSON_ID, confirmed: true, voiceprint: false });

  it("shows Unsaved changes when dirty, ahead of every other state", () => {
    expect(draftStatusFor(uncleared, PERSON_ID, true)).toEqual({
      label: "Unsaved changes",
      variant: "warning",
    });
  });

  it("shows Assigned when the draft is the confirmed filed person", () => {
    expect(draftStatusFor(uncleared, PERSON_ID, false)).toEqual({
      label: "Assigned",
      variant: "warning",
    });
  });

  it("shows Assigned (unconfirmed) for any other drafted person", () => {
    expect(draftStatusFor(uncleared, "someone-else", false).label).toBe("Assigned (unconfirmed)");
    expect(draftStatusFor(makeSubject({ confirmed: false }), PERSON_ID, false).label).toBe(
      "Assigned (unconfirmed)",
    );
  });

  it("shows Unreviewed with no drafted person", () => {
    expect(draftStatusFor(makeSubject(), "", false)).toEqual({
      label: "Unreviewed",
      variant: "neutral",
    });
  });

  it("trims the draft person id before comparing", () => {
    expect(draftStatusFor(uncleared, `  ${PERSON_ID}  `, false).label).toBe("Assigned");
    expect(draftStatusFor(makeSubject(), "   ", false).label).toBe("Unreviewed");
  });

  it("shows Cleared for a fully evidenced confirmed subject", () => {
    const cleared = makeSubject({
      confirmed: true,
      personId: PERSON_ID,
      faceTrackId: FACE_ID,
      face: true,
      voiceprint: true,
    });
    expect(draftStatusFor(cleared, PERSON_ID, false)).toEqual({
      label: "Cleared",
      variant: "success",
    });
  });
});

describe("missingEvidence", () => {
  it("lists nothing for a cleared subject", () => {
    expect(
      missingEvidence(
        makeSubject({
          confirmed: true,
          personId: PERSON_ID,
          faceTrackId: FACE_ID,
          face: true,
          voiceprint: true,
        }),
      ),
    ).toEqual([]);
  });

  it("names every missing gate", () => {
    const missing = missingEvidence(makeSubject());
    expect(missing).toHaveLength(4);
    expect(missing.join(" ")).toMatch(/match/);
    expect(missing.join(" ")).toMatch(/person/);
    expect(missing.join(" ")).toMatch(/face/);
    expect(missing.join(" ")).toMatch(/voiceprint/);
  });

  it("distinguishes an unconfirmed match from no match at all", () => {
    const unconfirmed = makeSubject({
      personId: PERSON_ID,
      faceTrackId: FACE_ID,
      face: true,
      voiceprint: true,
    });
    expect(missingEvidence(unconfirmed)).toEqual(["an unconfirmed match"]);
  });

  it("reports only the missing evidence on an otherwise complete match", () => {
    const subject = makeSubject({
      confirmed: true,
      personId: PERSON_ID,
      faceTrackId: null,
      voiceprint: false,
    });
    expect(missingEvidence(subject)).toEqual(["no face", "no voiceprint"]);
  });
});

describe("buildSubjects", () => {
  it("orders by first turn start and numbers the rows", () => {
    const subjects = buildSubjects({
      episode: makeEpisode(),
      matches: [],
      tracks: [],
      turns: [
        makeTurn({ id: "late", cluster: "B", start_s: 20, end_s: 25 }),
        makeTurn({ id: "early", cluster: "A", start_s: 5, end_s: 9 }),
        makeTurn({ id: "middle", cluster: "C", start_s: 10, end_s: 12 }),
      ],
    });
    expect(subjects.map((subject) => subject.cluster)).toEqual(["A", "C", "B"]);
    expect(subjects.map((subject) => subject.code)).toEqual([
      "SUBJECT 01",
      "SUBJECT 02",
      "SUBJECT 03",
    ]);
  });

  it("puts clusters without turns last, ordered by cluster name", () => {
    const subjects = buildSubjects({
      episode: makeEpisode(),
      matches: [makeMatch({ cluster: "zulu" }), makeMatch({ cluster: "alpha" })],
      tracks: [],
      turns: [makeTurn({ cluster: "speaker", start_s: 1, end_s: 2 })],
    });
    expect(subjects.map((subject) => subject.cluster)).toEqual(["speaker", "alpha", "zulu"]);
  });

  it("sums airtime and keeps the first and last heard bounds", () => {
    const [subject] = buildSubjects({
      episode: makeEpisode(),
      matches: [],
      tracks: [],
      turns: [
        makeTurn({ id: "t2", start_s: 30, end_s: 40 }),
        makeTurn({ id: "t1", start_s: 10, end_s: 15 }),
      ],
    });
    expect(subject.durationS).toBe(15);
    expect(subject.firstS).toBe(10);
    expect(subject.lastS).toBe(40);
    expect(subject.turnCount).toBe(2);
    expect(subject.turns.map((turn) => turn.id)).toEqual(["t1", "t2"]);
  });

  it("carries the match and mic source onto the subject", () => {
    const [subject] = buildSubjects({
      episode: makeEpisode({
        sources: [makeSource({ id: "mic-1", kind: "mic", key: "host" })],
      }),
      matches: [
        makeMatch({
          cluster: "mic:host",
          person_id: PERSON_ID,
          person_name: "Moran",
          face_track_id: FACE_ID,
          face: true,
          mic_key: "host",
          confirmed: true,
          voiceprint: true,
        }),
      ],
      tracks: [],
      turns: [],
    });
    expect(subject.personId).toBe(PERSON_ID);
    expect(subject.personName).toBe("Moran");
    expect(subject.micSourceId).toBe("mic-1");
    expect(subject.micKey).toBe("host");
    expect(subject.face).toBe(true);
    expect(subject.suggested).toBe(false);
  });

  it("derives the mic key from the cluster when the overview omits it", () => {
    const [subject] = buildSubjects({
      episode: makeEpisode(),
      matches: [],
      tracks: [],
      turns: [makeTurn({ cluster: "mic:guest", start_s: 1, end_s: 2 })],
    });
    expect(subject.micKey).toBe("guest");
    expect(subject.face).toBe(false);
  });

  it("marks an unconfirmed person suggestion as suggested", () => {
    const [subject] = buildSubjects({
      episode: makeEpisode(),
      matches: [makeMatch({ person_id: PERSON_ID, confirmed: false })],
      tracks: [],
      turns: [],
    });
    expect(subject.suggested).toBe(true);
  });
});

describe("nextSelectedCluster", () => {
  const cleared = makeSubject({
    cluster: "a",
    confirmed: true,
    personId: PERSON_ID,
    faceTrackId: FACE_ID,
    face: true,
    voiceprint: true,
  });
  const openB = makeSubject({ cluster: "b" });
  const openC = makeSubject({ cluster: "c" });

  it("defaults to the first uncleared subject", () => {
    expect(nextSelectedCluster([cleared, openB, openC], null)).toBe("b");
  });

  it("keeps the current selection when it still exists", () => {
    expect(nextSelectedCluster([cleared, openB, openC], "c")).toBe("c");
  });

  it("falls back to the first uncleared subject when the current one is gone", () => {
    expect(nextSelectedCluster([cleared, openB, openC], "gone")).toBe("b");
  });

  it("rotates to the next uncleared subject after a write", () => {
    expect(nextSelectedCluster([cleared, openB, openC], "b", "b")).toBe("c");
    expect(nextSelectedCluster([cleared, openB, openC], "c", "c")).toBe("b");
  });

  it("falls back to the written cluster when everything is cleared", () => {
    expect(nextSelectedCluster([cleared], null, "a")).toBe("a");
  });

  it("returns null for an empty queue", () => {
    expect(nextSelectedCluster([], null)).toBeNull();
  });
});

describe("isDraftDirty", () => {
  it("is clean when the draft equals the filed match", () => {
    const subject = makeSubject({ personId: PERSON_ID, faceTrackId: FACE_ID });
    expect(isDraftDirty(subject, { personId: PERSON_ID, faceTrackId: FACE_ID })).toBe(false);
  });

  it("treats empty drafts and null fields as equal", () => {
    expect(isDraftDirty(makeSubject(), { personId: "", faceTrackId: "" })).toBe(false);
  });

  it("is dirty when either side differs", () => {
    const subject = makeSubject({ personId: PERSON_ID, faceTrackId: FACE_ID });
    expect(isDraftDirty(subject, { personId: "", faceTrackId: FACE_ID })).toBe(true);
    expect(isDraftDirty(subject, { personId: PERSON_ID, faceTrackId: "" })).toBe(true);
  });
});

describe("latestVoiceprint", () => {
  it("returns null without prints", () => {
    expect(latestVoiceprint([], EPISODE_ID)).toBeNull();
  });

  it("flags the newest print as current only when it is from this episode", () => {
    const older = makeVoiceprint({
      id: "old",
      created_at: "2025-01-01T00:00:00Z",
      episode_id: EPISODE_ID,
    });
    const newerElsewhere = makeVoiceprint({
      id: "new",
      created_at: "2026-01-01T00:00:00Z",
      episode_id: "another-episode",
    });
    expect(latestVoiceprint([older, newerElsewhere], EPISODE_ID)).toEqual({
      print: newerElsewhere,
      current: false,
    });
    const newerHere = makeVoiceprint({
      id: "here",
      created_at: "2026-02-01T00:00:00Z",
      episode_id: EPISODE_ID,
    });
    expect(latestVoiceprint([older, newerElsewhere, newerHere], EPISODE_ID)).toEqual({
      print: newerHere,
      current: true,
    });
  });

  it("treats unparseable dates as oldest", () => {
    const invalid = makeVoiceprint({ id: "invalid", created_at: "not a date" });
    const valid = makeVoiceprint({
      id: "valid",
      created_at: "2026-01-01T00:00:00Z",
    });
    expect(latestVoiceprint([invalid, valid], EPISODE_ID)?.print.id).toBe("valid");
  });
});

describe("faceCandidates", () => {
  it("keeps the best track per face cluster, sorted by quality", () => {
    const candidates = faceCandidates(
      [
        makeTrack({ id: "low", cluster: "F1", quality: 0.2 }),
        makeTrack({ id: "best", cluster: "F1", quality: 0.9 }),
        makeTrack({ id: "other", cluster: "F2", quality: 0.5, source_id: "cam-2" }),
      ],
      [makeSource({ id: "cam-2", key: "cam2" })],
    );
    expect(candidates.map((candidate) => candidate.trackId)).toEqual(["best", "other"]);
    expect(candidates[1].angleKey).toBe("cam2");
  });

  it("falls back to Unknown camera when the angle is unknown", () => {
    const [candidate] = faceCandidates([makeTrack({ id: "t", source_id: "missing-source" })], []);
    expect(candidate.angleKey).toBe("Unknown camera");
  });
});

describe("presenceBins", () => {
  it("fills the bins covered by a turn", () => {
    const bins = presenceBins([makeTurn({ start_s: 0, end_s: 5 })], 10, 10);
    expect(bins).toHaveLength(10);
    expect(bins.slice(0, 5)).toEqual([1, 1, 1, 1, 1]);
    expect(bins.slice(5)).toEqual([0, 0, 0, 0, 0]);
  });

  it("never exceeds full coverage when turns overlap", () => {
    const bins = presenceBins(
      [makeTurn({ id: "a", start_s: 0, end_s: 8 }), makeTurn({ id: "b", start_s: 2, end_s: 9 })],
      10,
      10,
    );
    expect(Math.max(...bins)).toBeLessThanOrEqual(1);
  });

  it("clips turns to the episode", () => {
    const bins = presenceBins([makeTurn({ start_s: -5, end_s: 30 })], 10, 5);
    expect(bins).toEqual([1, 1, 1, 1, 1]);
  });

  it("returns zeroed bins for an unknown duration and none for bad bin counts", () => {
    expect(presenceBins([makeTurn()], 0, 4)).toEqual([0, 0, 0, 0]);
    expect(presenceBins([makeTurn()], 10, 0)).toEqual([]);
    expect(presenceBins([makeTurn()], 10, Number.NaN)).toEqual([]);
  });
});

describe("clipRange", () => {
  it("returns null without turns", () => {
    expect(clipRange([])).toBeNull();
  });

  it("picks the longest turn and caps the window", () => {
    expect(
      clipRange(
        [
          makeTurn({ id: "short", start_s: 0, end_s: 2 }),
          makeTurn({ id: "long", start_s: 10, end_s: 40 }),
        ],
        12,
      ),
    ).toEqual({ startS: 10, endS: 22 });
  });

  it("clamps a negative start and an end before the start", () => {
    expect(clipRange([makeTurn({ start_s: -3, end_s: -1 })], 12)).toEqual({
      startS: 0,
      endS: 0,
    });
  });
});

describe("micSourceFor", () => {
  const sources = [
    makeSource({ id: "mic-1", kind: "mic", key: "host" }),
    makeSource({ id: "cam-1", kind: "camera", key: "host" }),
  ];

  it("matches a mic:<key> cluster to its mic source", () => {
    expect(micSourceFor(sources, "mic:host")?.id).toBe("mic-1");
  });

  it("ignores non-mic clusters and unknown keys", () => {
    expect(micSourceFor(sources, "SPEAKER_00")).toBeNull();
    expect(micSourceFor(sources, "mic:guest")).toBeNull();
  });
});

describe("suggestionForCluster", () => {
  const suggestions = makeIdentitySuggestions({
    clusters: [
      makeClusterSuggestion({ cluster: "SPEAKER_01" }),
      makeClusterSuggestion({
        cluster: "SPEAKER_02",
        voice_candidates: [],
        face_suggestions: [],
      }),
    ],
  });

  it("returns the matching cluster suggestion by exact speaker cluster", () => {
    expect(suggestionForCluster(suggestions, "SPEAKER_01")?.cluster).toBe("SPEAKER_01");
  });

  it("returns null for an unknown cluster", () => {
    expect(suggestionForCluster(suggestions, "SPEAKER_99")).toBeNull();
  });

  it("does not key face suggestions by their detection cluster", () => {
    // The nested face suggestion's `cluster` is a face cluster like `FACE_00`,
    // never a speaker cluster, so it can never satisfy this lookup.
    expect(suggestionForCluster(suggestions, "FACE_00")).toBeNull();
  });

  it("tolerates a missing payload", () => {
    expect(suggestionForCluster(null, "SPEAKER_01")).toBeNull();
  });
});

describe("normalizeMicKey", () => {
  it("casefolds and strips non-alphanumerics", () => {
    expect(normalizeMicKey("  Host Mic! ")).toBe("hostmic");
    expect(normalizeMicKey("HOST")).toBe("host");
    expect(normalizeMicKey("mic-1")).toBe("mic1");
    expect(normalizeMicKey("---")).toBe("");
  });
});

describe("micPrefillPersonId", () => {
  const moran = makePerson({ id: PERSON_ID, name: "Moran" });
  const dana = makePerson({
    id: "person-dana",
    name: "Dana",
    aliases: ["Host Mic"],
    mics: [{ track_title: "Guest", gain_db: null }],
  });

  it("matches a unique person name", () => {
    expect(micPrefillPersonId("moran", [moran, dana])).toBe(PERSON_ID);
  });

  it("matches a unique alias, normalised both ways", () => {
    expect(micPrefillPersonId("host-mic", [moran, dana])).toBe("person-dana");
    expect(micPrefillPersonId("HOSTMIC", [moran, dana])).toBe("person-dana");
  });

  it("matches a unique mic track title", () => {
    expect(micPrefillPersonId("guest", [moran, dana])).toBe("person-dana");
  });

  it("returns null when two people match (ambiguous)", () => {
    const other = makePerson({ id: "person-other", name: "HOST" });
    const aliased = makePerson({
      id: "person-aliased",
      name: "Dana",
      aliases: ["host"],
    });
    expect(micPrefillPersonId("host", [aliased, other])).toBeNull();
    expect(micPrefillPersonId("hostmic", [dana, makePerson({ name: "HostMic" })])).toBeNull();
  });

  it("returns null with no match, an empty key, or an empty roster", () => {
    expect(micPrefillPersonId("nobody", [moran, dana])).toBeNull();
    expect(micPrefillPersonId("", [moran, dana])).toBeNull();
    expect(micPrefillPersonId(null, [moran, dana])).toBeNull();
    expect(micPrefillPersonId("moran", [])).toBeNull();
  });

  it("counts one person matching via several fields once", () => {
    const both = makePerson({
      id: "person-both",
      name: "Host",
      aliases: ["host"],
      mics: [{ track_title: "host", gain_db: null }],
    });
    expect(micPrefillPersonId("host", [moran, both])).toBe("person-both");
  });
});

describe("draftPersonHasFace", () => {
  const subject = makeSubject({ personId: PERSON_ID, face: true });
  const confirmedForOther = makeFaceCluster({
    key: "fc9",
    person_id: "person-dana",
    person_name: "Dana",
    confirmed: true,
  });

  it("is ready for the filed person with filed face evidence", () => {
    expect(draftPersonHasFace(subject, PERSON_ID)).toBe(true);
    expect(draftPersonHasFace(subject, `  ${PERSON_ID}  `)).toBe(true);
  });

  it("is ready for a draft person with a confirmed face cluster", () => {
    expect(draftPersonHasFace(subject, "person-dana", [confirmedForOther])).toBe(true);
  });

  it("is not ready for unconfirmed clusters, other people, or no person", () => {
    expect(
      draftPersonHasFace(subject, "person-dana", [{ ...confirmedForOther, confirmed: false }]),
    ).toBe(false);
    expect(draftPersonHasFace(subject, "person-dana")).toBe(false);
    expect(draftPersonHasFace(subject, "")).toBe(false);
    expect(draftPersonHasFace(subject, "   ")).toBe(false);
  });

  it("does not fall back to a legacy face track the backend excluded", () => {
    const legacy = makeSubject({ personId: PERSON_ID, face: false, faceTrackId: FACE_ID });
    expect(draftPersonHasFace(legacy, PERSON_ID)).toBe(false);
    expect(draftPersonHasFace(legacy, "person-dana")).toBe(false);
  });
});

describe("personsWithFaceEvidence", () => {
  it("unions filed subjects and confirmed clusters, counting each person once", () => {
    const subjects = [
      makeSubject({ personId: PERSON_ID, face: true }),
      makeSubject({ cluster: "b", personId: PERSON_ID, faceTrackId: FACE_ID, face: true }),
      makeSubject({ cluster: "c", personId: "person-dana" }),
    ];
    const clusters = [
      makeFaceCluster({ person_id: "person-dana", confirmed: true }),
      makeFaceCluster({ key: "fc2", person_id: PERSON_ID, confirmed: true }),
      makeFaceCluster({ key: "fc3", person_id: "person-unconfirmed" }),
    ];
    expect(personsWithFaceEvidence(subjects, clusters)).toEqual(
      new Set([PERSON_ID, "person-dana"]),
    );
  });

  it("does not count a stale legacy face track when face is false", () => {
    const excluded = makeSubject({
      personId: PERSON_ID,
      face: false,
      faceTrackId: FACE_ID,
    });
    expect(personsWithFaceEvidence([excluded])).toEqual(new Set());
  });
});

describe("resolveFaceSelection", () => {
  const previous = new Map<string, readonly string[]>([
    ["fc1", ["track-a"]],
    ["fc2", ["track-b"]],
  ]);

  it("trusts a fresh explicit key while it exists, else clears", () => {
    const fresh = [makeFaceCluster({ key: "fc1", track_ids: ["track-b"] })];
    expect(
      resolveFaceSelection({
        explicitKey: "fc1",
        currentKey: "fc2",
        previousTracksByKey: previous,
        freshClusters: fresh,
      }),
    ).toBe("fc1");
    expect(
      resolveFaceSelection({
        explicitKey: "fc9",
        currentKey: "fc2",
        previousTracksByKey: previous,
        freshClusters: fresh,
      }),
    ).toBeNull();
  });

  it("treats explicit null as clear, never as derive-by-key", () => {
    expect(
      resolveFaceSelection({
        explicitKey: null,
        currentKey: "fc2",
        previousTracksByKey: previous,
        freshClusters: [makeFaceCluster({ key: "fc2", track_ids: ["track-b"] })],
      }),
    ).toBeNull();
  });

  it("follows membership across renumbering on a generic reload", () => {
    // fc1 (track-a) vanished; track-b's cluster renumbered fc2 -> fc1.
    expect(
      resolveFaceSelection({
        currentKey: "fc2",
        previousTracksByKey: previous,
        freshClusters: [
          makeFaceCluster({ key: "fc1", track_ids: ["track-b"] }),
          makeFaceCluster({ key: "fc2", track_ids: ["track-c"] }),
        ],
      }),
    ).toBe("fc1");
  });

  it("keeps the same key when membership is unchanged", () => {
    expect(
      resolveFaceSelection({
        currentKey: "fc1",
        previousTracksByKey: previous,
        freshClusters: [
          makeFaceCluster({ key: "fc1", track_ids: ["track-a"] }),
          makeFaceCluster({ key: "fc2", track_ids: ["track-b"] }),
        ],
      }),
    ).toBe("fc1");
  });

  it("clears when the previous tracks no longer exist", () => {
    expect(
      resolveFaceSelection({
        currentKey: "fc1",
        previousTracksByKey: previous,
        freshClusters: [makeFaceCluster({ key: "fc1", track_ids: ["track-c"] })],
      }),
    ).toBeNull();
  });

  it("clears on an ambiguous membership tie", () => {
    expect(
      resolveFaceSelection({
        currentKey: "fc1",
        previousTracksByKey: new Map([["fc1", ["track-a", "track-b"]]]),
        freshClusters: [
          makeFaceCluster({ key: "fc1", track_ids: ["track-a"] }),
          makeFaceCluster({ key: "fc2", track_ids: ["track-b"] }),
        ],
      }),
    ).toBeNull();
  });

  it("clears with no current selection or unknown previous membership", () => {
    const fresh = [makeFaceCluster()];
    expect(
      resolveFaceSelection({
        currentKey: null,
        previousTracksByKey: previous,
        freshClusters: fresh,
      }),
    ).toBeNull();
    expect(
      resolveFaceSelection({
        currentKey: "fc9",
        previousTracksByKey: previous,
        freshClusters: fresh,
      }),
    ).toBeNull();
  });
});

describe("faceClusterLabel and faceClusterStatus", () => {
  it("uppercases the cluster key", () => {
    expect(faceClusterLabel("fc12")).toBe("FC12");
  });

  it("labels confirmed, unconfirmed, unidentified and mixed clusters", () => {
    expect(faceClusterStatus(makeFaceCluster({ person_id: PERSON_ID, confirmed: true }))).toEqual({
      label: "Confirmed",
      variant: "success",
    });
    expect(faceClusterStatus(makeFaceCluster({ person_id: PERSON_ID }))).toEqual({
      label: "Assigned (unconfirmed)",
      variant: "warning",
    });
    expect(faceClusterStatus(makeFaceCluster())).toEqual({
      label: "Unidentified",
      variant: "neutral",
    });
    expect(
      faceClusterStatus(makeFaceCluster({ person_id: PERSON_ID, confirmed: true, mixed: true })),
    ).toEqual({ label: "Mixed assignment", variant: "warning" });
  });
});

describe("matchStrengthLabel", () => {
  it("returns null when no score was recorded", () => {
    expect(matchStrengthLabel(0, 0)).toBeNull();
    expect(matchStrengthLabel(0)).toBeNull();
    expect(matchStrengthLabel(Number.NaN, 0)).toBeNull();
  });

  it("bands strong, likely, possible and weak from score and margin", () => {
    expect(matchStrengthLabel(0.9, 0.2)).toBe("Strong match");
    // A high score with a tiny margin over the runner-up is only possible:
    // the gap, not the score alone, decides closeness.
    expect(matchStrengthLabel(0.9, 0.02)).toBe("Possible match");
    expect(matchStrengthLabel(0.8, 0.12)).toBe("Likely match");
    expect(matchStrengthLabel(0.6, 0.01)).toBe("Possible match");
    expect(matchStrengthLabel(0.3, 0.01)).toBe("Weak match");
  });

  it("bands on the score alone when no margin was recorded", () => {
    expect(matchStrengthLabel(0.95)).toBe("Strong match");
    expect(matchStrengthLabel(0.75)).toBe("Likely match");
    expect(matchStrengthLabel(0.55)).toBe("Possible match");
    expect(matchStrengthLabel(0.2)).toBe("Weak match");
  });
});

describe("matchMethodLabel and faceAssignmentMethodLabel", () => {
  it("humanizes the methods the API already sends", () => {
    expect(matchMethodLabel("voice")).toBe("Voice match");
    expect(matchMethodLabel("face")).toBe("Face match");
    expect(matchMethodLabel("human")).toBe("Manual confirmation");
    expect(matchMethodLabel("manual")).toBe("Manual confirmation");
    expect(matchMethodLabel("auto")).toBe("Automatic match");
    expect(matchMethodLabel("carryover:abc-123")).toBe("Carried over from previous episode");
    expect(matchMethodLabel("")).toBeNull();
    expect(matchMethodLabel(null)).toBeNull();
    expect(matchMethodLabel("something-new")).toBe("something-new");
  });

  it("labels face assignment methods, keeping auto-assigned wording", () => {
    expect(faceAssignmentMethodLabel("auto")).toBe("Auto-assigned");
    expect(faceAssignmentMethodLabel("enrol")).toBe("Enrolled as exemplar");
    expect(faceAssignmentMethodLabel("human")).toBe("Manual confirmation");
    expect(faceAssignmentMethodLabel("")).toBeNull();
  });
});
