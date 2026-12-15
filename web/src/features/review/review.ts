import type { BadgeVariant } from "@ui";
import { api } from "../../api/client";
import type {
  ClusterSuggestion,
  FaceCluster,
  FaceTrack,
  IdentitySuggestions,
  Person,
  Source,
  SpeakerTurn,
  Voiceprint,
} from "../../api/types";
import type { BuildSubjectsInput, ClipRange, FaceCandidate, ReviewDraft, Subject } from "./types";

/** Stable display code for the queue: `SUBJECT 01`, `SUBJECT 02`, … */
export function subjectCode(index: number): string {
  return `SUBJECT ${String(index + 1).padStart(2, "0")}`;
}

/**
 * Shape the episode's clusters into review subjects.
 *
 * Clusters come from turns or an existing match. Rows are ordered by their
 * first turn start (clusters without turns go last) and then by cluster name,
 * so `SUBJECT nn` numbering survives reloads. Face tracks are not part of a
 * subject row; the evidence sheet builds candidates with `faceCandidates`.
 */
export function buildSubjects({ episode, matches, turns }: BuildSubjectsInput): Subject[] {
  const matchByCluster = new Map(matches.map((match) => [match.cluster, match]));
  const turnsByCluster = new Map<string, SpeakerTurn[]>();
  for (const turn of turns) {
    const bucket = turnsByCluster.get(turn.cluster);
    if (bucket) bucket.push(turn);
    else turnsByCluster.set(turn.cluster, [turn]);
  }

  const clusters = new Set([...turnsByCluster.keys(), ...matchByCluster.keys()]);

  const subjects = [...clusters].map((cluster): Subject => {
    const clusterTurns = [...(turnsByCluster.get(cluster) ?? [])].sort(
      (left, right) => left.start_s - right.start_s || left.end_s - right.end_s,
    );
    let durationS = 0;
    let firstS = 0;
    let lastS = 0;
    clusterTurns.forEach((turn, index) => {
      durationS += Math.max(0, turn.end_s - turn.start_s);
      if (index === 0) {
        firstS = turn.start_s;
        lastS = turn.end_s;
      } else {
        firstS = Math.min(firstS, turn.start_s);
        lastS = Math.max(lastS, turn.end_s);
      }
    });

    const match = matchByCluster.get(cluster);
    const personId = match?.person_id ?? null;
    const confirmed = match?.confirmed ?? false;

    return {
      cluster,
      code: "",
      turns: clusterTurns,
      turnCount: clusterTurns.length,
      durationS,
      firstS,
      lastS,
      personId,
      personName: match?.person_name ?? null,
      faceTrackId: match?.face_track_id ?? null,
      face: match?.face ?? false,
      micKey:
        match?.mic_key ??
        (cluster.startsWith("mic:") ? cluster.slice("mic:".length) || null : null),
      score: match?.score ?? 0,
      margin: match?.margin ?? 0,
      method: match?.method ?? "",
      confirmed,
      voiceprint: match?.voiceprint ?? false,
      micSourceId: micSourceFor(episode.sources, cluster)?.id ?? null,
      suggested: !confirmed && personId !== null,
    };
  });

  subjects.sort((left, right) => {
    const leftFirst = left.turns.length > 0 ? left.firstS : Number.POSITIVE_INFINITY;
    const rightFirst = right.turns.length > 0 ? right.firstS : Number.POSITIVE_INFINITY;
    if (leftFirst !== rightFirst) return leftFirst - rightFirst;
    return left.cluster.localeCompare(right.cluster);
  });

  return subjects.map((subject, index) => ({
    ...subject,
    code: subjectCode(index),
  }));
}

/**
 * Draft-aware status badge for one subject, shared by the sheet header and
 * the identity panel so both always agree. The draft person id is trimmed
 * before it is compared with the filed match.
 */
export function draftStatusFor(
  subject: Subject,
  draftPersonId: string,
  dirty: boolean,
): { label: string; variant: BadgeVariant } {
  if (dirty) return { label: "Unsaved changes", variant: "warning" };
  if (clearedSubject(subject)) return { label: "Cleared", variant: "success" };
  const personId = draftPersonId.trim();
  if (personId) {
    const confirmedMatch = subject.confirmed && personId === (subject.personId ?? "").trim();
    return {
      label: confirmedMatch ? "Assigned" : "Assigned (unconfirmed)",
      variant: "warning",
    };
  }
  return { label: "Unreviewed", variant: "neutral" };
}

/**
 * Whether the filed person carries face evidence. The backend overview `face`
 * flag is authoritative: it already includes non-excluded legacy tracks and
 * excludes excluded ones, so a stale `faceTrackId` must never re-admit them.
 */
export function subjectHasFace(subject: Subject): boolean {
  return subject.face;
}

/**
 * Whether `face` attaches to the person (face evidence belongs to the person,
 * not to the voice cluster). A confirmed face-cluster assignment to that
 * person counts, as does the subject's own filed face evidence when the
 * draft still names the filed person.
 */
export function draftPersonHasFace(
  subject: Subject,
  personId: string,
  clusters: readonly FaceCluster[] = [],
): boolean {
  const trimmed = personId.trim();
  if (!trimmed) return false;
  if (clusters.some((cluster) => cluster.confirmed && cluster.person_id === trimmed)) {
    return true;
  }
  return trimmed === (subject.personId ?? "") && subjectHasFace(subject);
}

/** Distinct people with face evidence, from filed subjects and confirmed face clusters. */
export function personsWithFaceEvidence(
  subjects: readonly Subject[],
  clusters: readonly FaceCluster[] = [],
): Set<string> {
  const persons = new Set<string>();
  for (const subject of subjects) {
    if (subject.personId && subjectHasFace(subject)) persons.add(subject.personId);
  }
  for (const cluster of clusters) {
    if (cluster.confirmed && cluster.person_id) persons.add(cluster.person_id);
  }
  return persons;
}

/** A committed subject is cleared only when the match is confirmed and carries all three evidence gates. */
export function clearedSubject(subject: Subject): boolean {
  return (
    subject.confirmed && Boolean(subject.personId) && subjectHasFace(subject) && subject.voiceprint
  );
}

/**
 * The queue selection a load should land on.
 *
 * `after` is set by a write-triggered reload: rotate to the next uncleared
 * subject after that cluster (wrapping), falling back to the written cluster
 * when everything is cleared. Without `after`, keep the current selection when
 * it still exists, else start at the first uncleared subject (or the first
 * subject when all are cleared).
 */
export function nextSelectedCluster(
  subjects: Subject[],
  current: string | null,
  after?: string,
): string | null {
  if (subjects.length === 0) return null;
  if (after) {
    const index = subjects.findIndex((subject) => subject.cluster === after);
    const ordered =
      index >= 0 ? [...subjects.slice(index + 1), ...subjects.slice(0, index + 1)] : subjects;
    const next = ordered.find((subject) => !clearedSubject(subject) && subject.cluster !== after);
    return next?.cluster ?? (index >= 0 ? after : ordered[0]?.cluster) ?? null;
  }
  if (current && subjects.some((subject) => subject.cluster === current)) {
    return current;
  }
  const firstUncleared = subjects.find((subject) => !clearedSubject(subject));
  return (firstUncleared ?? subjects[0])?.cluster ?? null;
}

/** Whether a pending draft differs from the subject's filed match. */
export function isDraftDirty(subject: Subject, draft: ReviewDraft): boolean {
  return (
    draft.personId !== (subject.personId ?? "") || draft.faceTrackId !== (subject.faceTrackId ?? "")
  );
}

/**
 * Why one committed subject is not cleared for export, in a stable order.
 * Mirrors the API's `_missing_evidence` guard so the UI reason and the 409
 * detail say the same thing.
 */
export function missingEvidence(subject: Subject): string[] {
  const missing: string[] = [];
  if (!subject.confirmed) {
    missing.push(subject.personId ? "an unconfirmed match" : "no stamped match");
  }
  if (!subject.personId) missing.push("no person");
  if (!subjectHasFace(subject)) missing.push("no face");
  if (!subject.voiceprint) missing.push("no voiceprint");
  return missing;
}

/**
 * One face candidate per face cluster (the highest quality track), across
 * every camera angle, best quality first.
 */
export function faceCandidates(tracks: FaceTrack[], sources: Source[]): FaceCandidate[] {
  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const bestByCluster = new Map<string, FaceTrack>();
  for (const track of tracks) {
    const existing = bestByCluster.get(track.cluster);
    if (!existing || track.quality > existing.quality) {
      bestByCluster.set(track.cluster, track);
    }
  }

  return [...bestByCluster.values()]
    .map((track) => ({
      trackId: track.id,
      cluster: track.cluster,
      angleKey: sourceById.get(track.source_id)?.key ?? "Unknown camera",
      startS: track.start_s,
      endS: track.end_s,
      quality: track.quality,
      thumbUrl: api.faceThumbUrl(track.id),
    }))
    .sort((left, right) => right.quality - left.quality);
}

/**
 * Speaking coverage per bin, as a 0..1 fraction of each bin covered by any
 * turn. Turns are clipped to the episode and overlapping turns never exceed 1.
 */
export function presenceBins(turns: SpeakerTurn[], durationS: number, binCount = 180): number[] {
  if (!Number.isFinite(binCount) || binCount <= 0) return [];
  const bins = new Array<number>(Math.floor(binCount)).fill(0);
  if (!Number.isFinite(durationS) || durationS <= 0) return bins;

  const binWidth = durationS / bins.length;
  for (const turn of turns) {
    const start = Math.max(0, Math.min(turn.start_s, durationS));
    const end = Math.max(0, Math.min(turn.end_s, durationS));
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    const firstBin = Math.floor(start / binWidth);
    const lastBin = Math.min(bins.length - 1, Math.ceil(end / binWidth) - 1);
    for (let bin = firstBin; bin <= lastBin; bin += 1) {
      const binStart = bin * binWidth;
      const overlap = Math.min(end, binStart + binWidth) - Math.max(start, binStart);
      if (overlap > 0) bins[bin] += overlap;
    }
  }

  return bins.map((covered) => Math.min(1, covered / binWidth));
}

/** The longest turn as a playable window, capped at `maxSeconds`. */
export function clipRange(turns: SpeakerTurn[], maxSeconds = 12): ClipRange | null {
  if (turns.length === 0) return null;

  let longest = turns[0];
  let longestLength = Math.max(0, longest.end_s - longest.start_s);
  for (const turn of turns) {
    const length = Math.max(0, turn.end_s - turn.start_s);
    if (length > longestLength) {
      longest = turn;
      longestLength = length;
    }
  }

  const startS = Math.max(0, longest.start_s);
  const cap = Math.max(0, maxSeconds);
  const endS = Math.min(Math.max(longest.end_s, startS), startS + cap);
  return { startS, endS };
}

/** Normalise a mic key or person label for matching: casefold, strip non-alphanumerics. */
export function normalizeMicKey(value: string): string {
  return value.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
}

/**
 * The unique person a dedicated mic key names, matched (normalised) against
 * person names, aliases and mic track titles. Ambiguous or absent matches
 * prefill nothing; a prefill is a draft suggestion, never a confirmation.
 */
export function micPrefillPersonId(
  micKey: string | null | undefined,
  people: readonly Person[],
): string | null {
  const needle = normalizeMicKey(micKey ?? "");
  if (!needle) return null;
  const matches = people.filter((person) => {
    const labels = [
      person.name,
      ...(person.aliases ?? []),
      ...(person.mics ?? []).map((mic) => mic.track_title),
    ];
    return labels.some((label) => normalizeMicKey(label) === needle);
  });
  return matches.length === 1 ? matches[0].id : null;
}

/** Display label for a dedicated-mic subject: the mic key, uppercased. */
export function subjectMicLabel(subject: Subject): string | null {
  return subject.micKey ? subject.micKey.toUpperCase() : null;
}

/** Display label for a face cluster key (`fc1` → `FC1`). */
export function faceClusterLabel(key: string): string {
  return key.toUpperCase();
}

/**
 * Re-derive the selected face-cluster key after a reload. Cluster keys are
 * recomputed server-side on every read, so a retained key can silently point
 * at a different cluster after renumbering.
 *
 * - `explicitKey` string: a fresh key returned by a write; trust it while it
 *   exists in the fresh list.
 * - `explicitKey` null: clear the selection (explicit sentinel, distinct
 *   from "not specified").
 * - `explicitKey` undefined (generic reload): match the previously selected
 *   cluster's tracks against the fresh clusters and land on the unique best
 *   overlap; no overlap or a tie clears the selection.
 */
export function resolveFaceSelection({
  explicitKey,
  currentKey,
  previousTracksByKey,
  freshClusters,
}: {
  explicitKey?: string | null;
  currentKey: string | null;
  previousTracksByKey: ReadonlyMap<string, readonly string[]>;
  freshClusters: readonly FaceCluster[];
}): string | null {
  if (explicitKey === null) return null;
  if (explicitKey !== undefined) {
    return freshClusters.some((cluster) => cluster.key === explicitKey) ? explicitKey : null;
  }
  if (!currentKey) return null;
  const previousTracks = previousTracksByKey.get(currentKey);
  if (!previousTracks || previousTracks.length === 0) return null;
  const previousSet = new Set(previousTracks);
  let bestKey: string | null = null;
  let bestScore = 0;
  let tied = false;
  for (const cluster of freshClusters) {
    const overlap = cluster.track_ids.filter((trackId) => previousSet.has(trackId)).length;
    if (overlap === 0) continue;
    if (overlap > bestScore) {
      bestScore = overlap;
      bestKey = cluster.key;
      tied = false;
    } else if (overlap === bestScore) {
      tied = true;
    }
  }
  return tied ? null : bestKey;
}

/** Display status for one face cluster's person assignment. */
export function faceClusterStatus(cluster: FaceCluster): { label: string; variant: BadgeVariant } {
  if (cluster.mixed) return { label: "Mixed assignment", variant: "warning" };
  if (cluster.confirmed) return { label: "Confirmed", variant: "success" };
  if (cluster.person_id) {
    return { label: "Assigned (unconfirmed)", variant: "warning" };
  }
  return { label: "Unidentified", variant: "neutral" };
}

/**
 * Plain-language strength for a recorded match score/margin pair, shown next
 * to the numbers so a score is never colour- or number-only. Returns null
 * when no score was recorded (an unmatched cluster carries 0/0), so callers
 * show nothing rather than claiming a weak match. These bands are purely
 * descriptive: whether a match is accepted stays with the backend
 * thresholds, never with this label.
 */
export function matchStrengthLabel(score: number, margin?: number | null): string | null {
  if (!Number.isFinite(score)) return null;
  const gap = margin == null || !Number.isFinite(margin) ? undefined : margin;
  if (score === 0 && (gap === undefined || gap === 0)) return null;
  if (score >= 0.85 && (gap === undefined || gap >= 0.1)) return "Strong match";
  if (score >= 0.7 && (gap === undefined || gap >= 0.05)) return "Likely match";
  if (score >= 0.5) return "Possible match";
  return "Weak match";
}

/**
 * Human label for a match method already present on the page's API
 * responses (voice, face, human, auto, carryover:<episode id>).
 * Unknown values pass through unchanged so no provenance is hidden.
 */
export function matchMethodLabel(method: string | null | undefined): string | null {
  const raw = (method ?? "").trim();
  if (!raw) return null;
  const normalised = raw.toLowerCase();
  if (normalised === "voice") return "Voice match";
  if (normalised === "face") return "Face match";
  if (normalised === "human" || normalised === "manual") return "Manual confirmation";
  if (normalised === "auto") return "Automatic match";
  if (normalised.startsWith("carryover:")) return "Carried over from previous episode";
  if (normalised === "enrol") return "Enrolled as exemplar";
  return raw;
}

/** Human label for a face cluster's assignment_method (auto, enrol, ...). */
export function faceAssignmentMethodLabel(method: string | null | undefined): string | null {
  const raw = (method ?? "").trim();
  if (!raw) return null;
  if (raw.toLowerCase() === "auto") return "Auto-assigned";
  return matchMethodLabel(raw);
}

/** The mic source feeding a `mic:<key>` cluster, if the episode has one. */
export function micSourceFor(sources: Source[], cluster: string): Source | null {
  if (!cluster.startsWith("mic:")) return null;
  const key = cluster.slice("mic:".length);
  return sources.find((source) => source.kind === "mic" && source.key === key) ?? null;
}

/**
 * The advisory suggestion for one subject, by exact speaker cluster.
 *
 * A cluster suggestion's own `cluster` is the speaker cluster; the nested
 * face suggestions carry the face track's detection cluster, so they must
 * never be used for this lookup.
 */
export function suggestionForCluster(
  suggestions: IdentitySuggestions | null | undefined,
  cluster: string,
): ClusterSuggestion | null {
  return suggestions?.clusters.find((item) => item.cluster === cluster) ?? null;
}

/** The newest voiceprint by `created_at`, flagged when it is from this episode. */
export function latestVoiceprint(
  prints: Voiceprint[],
  episodeId: string,
): { print: Voiceprint; current: boolean } | null {
  if (prints.length === 0) return null;

  const createdAt = (print: Voiceprint) => {
    const time = Date.parse(print.created_at);
    return Number.isNaN(time) ? 0 : time;
  };

  let newest = prints[0];
  let newestTime = createdAt(newest);
  for (const print of prints.slice(1)) {
    const time = createdAt(print);
    if (time > newestTime) {
      newest = print;
      newestTime = time;
    }
  }

  return { print: newest, current: newest.episode_id === episodeId };
}
