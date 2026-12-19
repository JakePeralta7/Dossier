import type { FaceCluster, MatchOverview, Voiceprint } from "../../api/types";
import { clearedSubject, personsWithFaceEvidence, subjectMicLabel } from "../review/review";
import type { ReviewDraft, Subject } from "../review/types";
import { EMPTY_DRAFT } from "./useMappingCaseFile";

export interface MappingSummary {
  clearedCount: number;
  faceCount: number;
  voiceCount: number;
  dirtySubjects: Subject[];
  incompleteSubjects: Subject[];
  /** Human-readable reasons the export is blocked; empty when it is not. */
  blockers: string[];
  disabledReason: string | null;
}

export interface MappingSummaryInput {
  subjects: Subject[];
  drafts: Record<string, ReviewDraft>;
  rows: MatchOverview[];
  faceClusters: FaceCluster[];
  /** Cached voiceprints for a person (undefined when the cache has none). */
  voiceprintsFor: (personId: string) => Voiceprint[] | undefined;
  /** A stamp/withdraw is in flight. */
  stampInProgress: boolean;
}

/** Display name for a subject: person, then mic label, then code. */
export function subjectName(subject: Subject): string {
  return subject.personName ?? subjectMicLabel(subject) ?? subject.code;
}

/**
 * The MappingPage header counts and the export gate, as one pure derivation:
 * faces count people with face evidence once, voices count each draft person
 * once (draft wins over the filed match) and export is blocked while any
 * subject is uncleared, dirty or being stamped.
 */
export function summarizeMapping({
  subjects,
  drafts,
  rows,
  faceClusters,
  voiceprintsFor,
  stampInProgress,
}: MappingSummaryInput): MappingSummary {
  const rowByCluster = new Map(rows.map((row) => [row.cluster, row]));
  const dirtySubjects = subjects.filter((subject) => {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const row = rowByCluster.get(subject.cluster);
    return (
      draft.personId !== (row?.person_id ?? "") || draft.faceTrackId !== (row?.face_track_id ?? "")
    );
  });
  const clearedCount = subjects.filter(clearedSubject).length;
  const faceCount = personsWithFaceEvidence(subjects, faceClusters).size;
  const countedVoicePersons = new Set<string>();
  let voiceCount = 0;
  for (const subject of subjects) {
    const draft = drafts[subject.cluster] ?? EMPTY_DRAFT;
    const personId = draft.personId || subject.personId || "";
    if (!personId || countedVoicePersons.has(personId)) continue;
    countedVoicePersons.add(personId);
    const cached = voiceprintsFor(personId);
    const hasVoice =
      cached !== undefined
        ? cached.length > 0
        : subject.personId === personId && subject.voiceprint;
    if (hasVoice) voiceCount += 1;
  }

  const incompleteSubjects = subjects.filter((subject) => !clearedSubject(subject));
  const blockers: string[] = [];
  if (incompleteSubjects.length > 0) {
    blockers.push(
      `${incompleteSubjects.length} of ${subjects.length} subjects not cleared (${incompleteSubjects.map(subjectName).join(", ")})`,
    );
  }
  if (dirtySubjects.length > 0) {
    blockers.push(`unsaved changes on ${dirtySubjects.map(subjectName).join(", ")}`);
  }
  if (stampInProgress) blockers.push("a stamp is in progress");

  return {
    clearedCount,
    faceCount,
    voiceCount,
    dirtySubjects,
    incompleteSubjects,
    blockers,
    disabledReason: blockers.length > 0 ? `Export blocked: ${blockers.join("; ")}.` : null,
  };
}
