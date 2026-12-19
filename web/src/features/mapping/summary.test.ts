import { describe, expect, it } from "vitest";
import { makeFaceCluster, makeMatch, makeSubject, makeVoiceprint } from "../../test/fixtures";
import { summarizeMapping } from "./summary";

const noVoices = () => undefined;

describe("summarizeMapping", () => {
  it("counts cleared subjects, face evidence and distinct draft voice persons", () => {
    const subjects = [
      makeSubject({
        cluster: "a",
        personId: "p1",
        personName: "Moran",
        confirmed: true,
        face: true,
        voiceprint: true,
      }),
      makeSubject({ cluster: "b", personId: "p2", face: false, voiceprint: false }),
    ];
    const summary = summarizeMapping({
      subjects,
      drafts: { b: { personId: "p1", faceTrackId: "" } },
      rows: [],
      faceClusters: [makeFaceCluster({ key: "fc1", confirmed: true, person_id: "p3" })],
      voiceprintsFor: noVoices,
      stampInProgress: false,
    });
    expect(summary.clearedCount).toBe(1);
    // p1 from the filed subject, p3 from the confirmed cluster.
    expect(summary.faceCount).toBe(2);
    // The draft on b points at p1, which already has a voiceprint: counted once.
    expect(summary.voiceCount).toBe(1);
  });

  it("prefers cached voiceprints over the filed flag, including an empty cache", () => {
    const subjects = [
      makeSubject({ cluster: "a", personId: "p1", voiceprint: true }),
      makeSubject({ cluster: "b", personId: "p2", voiceprint: true }),
    ];
    const cache = new Map([
      ["p1", []],
      ["p2", [makeVoiceprint()]],
    ]);
    const summary = summarizeMapping({
      subjects,
      drafts: {},
      rows: [],
      faceClusters: [],
      voiceprintsFor: (personId) => cache.get(personId),
      stampInProgress: false,
    });
    expect(summary.voiceCount).toBe(1);
  });

  it("flags dirty drafts against the filed row and blocks export", () => {
    const subjects = [makeSubject({ cluster: "a", personName: "Moran" })];
    const summary = summarizeMapping({
      subjects,
      drafts: { a: { personId: "p9", faceTrackId: "" } },
      rows: [makeMatch({ cluster: "a", person_id: null })],
      faceClusters: [],
      voiceprintsFor: noVoices,
      stampInProgress: true,
    });
    expect(summary.dirtySubjects.map((subject) => subject.cluster)).toEqual(["a"]);
    expect(summary.blockers).toEqual([
      "1 of 1 subjects not cleared (Moran)",
      "unsaved changes on Moran",
      "a stamp is in progress",
    ]);
    expect(summary.disabledReason).toBe(
      "Export blocked: 1 of 1 subjects not cleared (Moran); unsaved changes on Moran; a stamp is in progress.",
    );
  });

  it("leaves the export unblocked when every subject is cleared and saved", () => {
    const summary = summarizeMapping({
      subjects: [
        makeSubject({
          cluster: "a",
          confirmed: true,
          personId: "p1",
          face: true,
          voiceprint: true,
        }),
      ],
      drafts: {},
      rows: [],
      faceClusters: [],
      voiceprintsFor: noVoices,
      stampInProgress: false,
    });
    expect(summary.blockers).toEqual([]);
    expect(summary.disabledReason).toBeNull();
  });
});
