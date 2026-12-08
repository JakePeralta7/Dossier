import type {
  EpisodeDetail,
  FaceTrack,
  MatchOverview,
  SpeakerTurn,
} from '../../api/types';

/** The pending identity and face choices for one subject, not yet stamped. */
export type ReviewDraft = { personId: string; faceTrackId: string };

/** One diarization cluster shaped for the review queue and sheet. */
export interface Subject {
  cluster: string;
  code: string;
  turns: SpeakerTurn[];
  turnCount: number;
  durationS: number;
  firstS: number;
  lastS: number;
  personId: string | null;
  personName: string | null;
  faceTrackId: string | null;
  score: number;
  margin: number;
  method: string;
  confirmed: boolean;
  voiceprint: boolean;
  micSourceId: string | null;
  suggested: boolean;
}

/** One face track offered as evidence, best track per face cluster. */
export interface FaceCandidate {
  trackId: string;
  cluster: string;
  angleKey: string;
  startS: number;
  endS: number;
  quality: number;
  thumbUrl: string;
}

/** The three evidence gates for stamping an identity. */
export interface Clearance {
  identity: boolean;
  face: boolean;
  voice: boolean;
  cleared: boolean;
}

/** A playable window inside one speaker turn. */
export type ClipRange = { startS: number; endS: number };

/** Everything the review page loads before building its subject queue. */
export type BuildSubjectsInput = {
  episode: EpisodeDetail;
  matches: MatchOverview[];
  tracks: FaceTrack[];
  turns: SpeakerTurn[];
};
