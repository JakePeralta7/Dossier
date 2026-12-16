/**
 * HTTP types used by the UI.
 *
 * Request and response shapes come from `schema.d.ts`, generated from the
 * backend's OpenAPI schema with `npm run gen:api`. WebSocket messages are not
 * part of OpenAPI and are declared by hand below; keep them in step with
 * `app/api/websocket.py` when it lands.
 */
import type { JobKindId } from "../core/jobKinds";
import type { components } from "./schema";

type Schemas = components["schemas"];

export type Health = Schemas["HealthOut"];
export type AuthSession = Schemas["AuthSessionOut"];
export type AuthUser = Schemas["AuthUserOut"];
export type Ready = Schemas["ReadyOut"];
export type ReadyChecks = Schemas["ReadyChecks"];
export type ModelsState = "not_started" | "downloading" | "complete" | "failed" | "partial";
export type OperatorSettings = Schemas["OperatorSettingsOut"];
/**
 * The `models_*` fields are intersected onto the generated shape until the
 * controller regenerates `schema.d.ts` from the updated backend contract;
 * once regenerated they carry the same declarations, so this stays valid.
 */
export type SetupStatus = Schemas["SetupStatusOut"] & {
  models_state: ModelsState;
  models_total: number;
  models_done: number;
  models_current: string | null;
  models_error_code: string | null;
};
export type S3ConnectionTest = Schemas["S3ConnectionTestOut"];
export type S3AddressingStyle = Schemas["SetupCompleteRequest"]["s3_addressing_style"];

// Unified Settings UI (GET/PUT /api/settings, POST /api/settings/test-s3).
export type SettingsView = Schemas["SettingsOut"];
export type SettingsUpdateResult = Schemas["SettingsUpdateOut"];
export type SettingField = Schemas["SettingFieldOut"];
export type SettingGroup = Schemas["SettingGroupOut"];
export type SettingSection = Schemas["SettingSectionOut"];
export type BootstrapFact = Schemas["BootstrapFactOut"];
export type SettingsS3TestInput = Schemas["SettingsS3TestRequest"];

export type Season = Schemas["SeasonOut"];
export type Show = Schemas["ShowOut"];
export type ShowDetail = Schemas["ShowDetailOut"];
export type Episode = Schemas["EpisodeOut"];
export type EpisodeDetail = Schemas["EpisodeDetailOut"];
export type EpisodeStatus = Schemas["EpisodeStatus"];
export type Source = Schemas["SourceOut"];
export type FaceTrack = Schemas["FaceTrackOut"];
export type SpeakerTurn = Schemas["SpeakerTurnOut"];
export type SpeakerAudit = Schemas["SpeakerAuditOut"];
export type EpisodeStats = Schemas["EpisodeStatsOut"];
export type RollupStats = Schemas["RollupStatsOut"];
export type PersonStats = Schemas["PersonStatsOut"];
export type PairOverlap = Schemas["PairOverlapOut"];
export type CoverageStats = Schemas["CoverageStatsOut"];
export type SpeakerResolution = Schemas["SpeakerResolutionOut"];
export type EvidenceCandidate = Schemas["EvidenceCandidateOut"];
export type UnattributedTurn = Schemas["UnattributedTurnOut"];
export type TurnSpeakerOverride = Schemas["TurnSpeakerOverrideOut"];
export type Transcript = Schemas["TranscriptOut"];
export type TranscriptSegment = Schemas["TranscriptSegmentOut"];
export type Job = Schemas["JobOut"];
export type Person = Schemas["PersonOut"];
export type PersonDetail = Schemas["PersonDetailOut"];
export type Voiceprint = Schemas["VoiceprintOut"];
export type Faceprint = Schemas["FaceprintOut"];
export type MatchOverview = Schemas["MatchOverviewOut"];
export type CarryoverPreview = Schemas["CarryoverPreviewOut"];
export type CarryoverPreviewRow = Schemas["CarryoverPreviewRowOut"];
export type CarryoverConfirm = Schemas["CarryoverConfirmOut"];
export type PersonMatch = Schemas["MatchOut"];
export type FaceCluster = Schemas["FaceClusterOut"];
export type FaceClusters = Schemas["FaceClustersOut"];
export type FaceClusterSuggestion = Schemas["FaceClusterSuggestionOut"];
export type FaceConflict = Schemas["FaceConflictOut"];
export type FaceClusterEnrolOut = Schemas["FaceClusterEnrolOut"];
export type SeedProposal = Schemas["SeedProposalOut"];
export type SeedProposals = Schemas["SeedProposalsOut"];
export type AutoAssignFit = Schemas["AutoAssignFitOut"];
export type AutoAssignResult = Schemas["AutoAssignResultOut"];
export type AutoAssignRun = Schemas["AutoAssignRunOut"];
export type DeriveSeatsOut = Schemas["DeriveSeatsOut"];
export type Seat = Schemas["SeatOut"];
export type SeatOut = Schemas["SeatOut"];
export type Mic = Schemas["MicOut"];
export type IdentityCandidate = Schemas["IdentityCandidateOut"];
export type FaceSuggestion = Schemas["FaceSuggestionOut"];
export type ClusterSuggestion = Schemas["ClusterSuggestionOut"];
export type IdentitySuggestions = Schemas["IdentitySuggestionsOut"];
export type Model = Schemas["ModelOut"];
export type TrainingRun = Schemas["TrainingRunOut"];
export type TrainingRunCreate = Schemas["TrainingRunCreate"];
export type ModelKind = Model["kind"];
export type EditSession = Schemas["EditSessionOut"];
export type EditBundle = Schemas["EditBundleOut"];
export type EditRevision = Schemas["EditRevisionOut"];

export type Resource = Schemas["ResourceOut"];
export type ResourceUpdate = Schemas["ResourceUpdate"];

/** The catalog kinds, in display order; mirrors the server's `RESOURCE_KINDS`. */
export type ResourceKind = "font" | "end_card" | "brand" | "sfx";

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

/** The single error envelope every failing API response uses. */
export type ApiErrorBody = Schemas["ErrorOut"];

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
/**
 * Every backend job kind, aliased to the presentation registry keys
 * (core/jobKinds) instead of a hand-kept subset — the registry
 * contract test pins the key set to the backend registrations. The
 * generated transport type stays an open string (JobOut.kind), so this
 * widens no generated surface.
 */
export type JobKind = JobKindId;

/**
 * One `/ws/jobs` frame. The server sends exactly this type and nothing else
 * (no heartbeat): see `app/api/websocket.py`.
 */
export interface JobsMessage {
  type: "jobs";
  items: Job[];
}

// Type-level guard: the declared shape must stay identical to the server
// payload. Exact (not merely bidirectional assignability) so an added optional
// key (for example a re-introduced `heartbeat?`) or a widened `type`/`items`
// fails the web typecheck.
type Exact<A, B> =
  (<G>() => G extends A ? 1 : 2) extends <G>() => G extends B ? 1 : 2 ? true : false;
type Expect<T extends true> = T;
export type JobsMessageMatchesServer = Expect<Exact<JobsMessage, { type: "jobs"; items: Job[] }>>;
