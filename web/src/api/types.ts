/**
 * HTTP types used by the UI.
 *
 * Request and response shapes come from `schema.d.ts`, generated from the
 * backend's OpenAPI schema with `npm run gen:api`. WebSocket messages are not
 * part of OpenAPI and are declared by hand below; keep them in step with
 * `app/api/websocket.py` when it lands.
 */
import type { components } from './schema';

type Schemas = components['schemas'];

export type Health = Schemas['HealthOut'];
export type Ready = Schemas['ReadyOut'];
export type ReadyChecks = Schemas['ReadyChecks'];

export type Show = Schemas['ShowOut'];
export type ShowDetail = Schemas['ShowDetailOut'];
export type Episode = Schemas['EpisodeOut'];
export type EpisodeDetail = Schemas['EpisodeDetailOut'];
export type EpisodeStatus = Schemas['EpisodeStatus'];
export type Source = Schemas['SourceOut'];
export type FaceTrack = Schemas['FaceTrackOut'];
export type SpeakerTurn = Schemas['SpeakerTurnOut'];
export type Job = Schemas['JobOut'];
export type Person = Schemas['PersonOut'];
export type PersonDetail = Schemas['PersonDetailOut'];
export type Voiceprint = Schemas['VoiceprintOut'];
export type MatchOverview = Schemas['MatchOverviewOut'];
export type PersonMatch = Schemas['MatchOut'];
export type Model = Schemas['ModelOut'];
export type TrainingRun = Schemas['TrainingRunOut'];
export type TrainingRunCreate = Schemas['TrainingRunCreate'];
export type ModelKind = Model['kind'];

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface StorageRoot {
  name: string;
  kind: string;
  path: string;
  read_only: boolean;
  description: string;
}

export interface StorageEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size: number;
  media_type: string;
}

export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
export type JobKind =
  | 'ingest_episode'
  | 'probe_source'
  | 'analyze_episode'
  | 'detect_faces'
  | 'diarize_episode'
  | 'detect_asd'
  | 'embed_voices'
  | 'embed_faces'
  | 'export_labels'
  | 'train_asd'
  | 'train_voice'
  | 'eval_run';

export interface JobStatusMessage {
  type: 'job';
  job_id: string;
  status: JobStatus;
  progress: number;
  message: string;
}

export interface JobHeartbeatMessage {
  type: 'heartbeat';
}

export type JobMessage = JobStatusMessage | JobHeartbeatMessage;
