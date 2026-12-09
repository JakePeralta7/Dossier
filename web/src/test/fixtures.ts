import type {
  EpisodeDetail,
  FaceTrack,
  Job,
  MatchOverview,
  Person,
  ShowDetail,
  Source,
  SpeakerTurn,
  Voiceprint,
} from '../api/types';
import type { Subject } from '../features/review/types';

export const EPISODE_ID = '11111111-1111-4111-8111-111111111111';
export const SHOW_ID = '22222222-2222-4222-8222-222222222222';
export const PERSON_ID = '33333333-3333-4333-8333-333333333333';
export const FACE_ID = '44444444-4444-4444-8444-444444444444';

export function makeSource(overrides: Partial<Source> = {}): Source {
  return {
    id: 'source-mic',
    kind: 'mic',
    key: 'host',
    path: 'audio/host.wav',
    root: '',
    role: '',
    stream_index: null,
    sha256: 'source-sha',
    width: null,
    height: null,
    fps: null,
    sample_rate: 48000,
    channels: 1,
    ...overrides,
  };
}

export function makeEpisode(overrides: Partial<EpisodeDetail> = {}): EpisodeDetail {
  return {
    id: EPISODE_ID,
    show_id: SHOW_ID,
    title: 'Pilot',
    source_hash: null,
    duration_s: 600,
    status: 'ready',
    storage: 'managed',
    media_root: '',
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-02T00:00:00Z',
    sources: [makeSource()],
    ...overrides,
  };
}

export function makeShow(overrides: Partial<ShowDetail> = {}): ShowDetail {
  return {
    id: SHOW_ID,
    name: 'Late Night',
    language: 'en',
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    people: [],
    ...overrides,
  };
}

export function makePerson(overrides: Partial<Person> = {}): Person {
  return {
    id: PERSON_ID,
    show_id: SHOW_ID,
    name: 'Moran',
    role: 'host',
    aliases: [],
    consent: {},
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    ...overrides,
  };
}

export function makeTurn(overrides: Partial<SpeakerTurn> = {}): SpeakerTurn {
  return {
    id: 'turn-1',
    episode_id: EPISODE_ID,
    cluster: 'SPEAKER_00',
    start_s: 0,
    end_s: 10,
    origin: 'diarization',
    confidence: 0.9,
    overlap: null,
    asd_score: null,
    face_track_id: null,
    ...overrides,
  };
}

export function makeTrack(overrides: Partial<FaceTrack> = {}): FaceTrack {
  return {
    id: FACE_ID,
    episode_id: EPISODE_ID,
    source_id: 'source-mic',
    start_s: 0,
    end_s: 10,
    cx: 0.5,
    cy: 0.5,
    w: 0.2,
    h: 0.2,
    cluster: 'FACE_00',
    quality: 0.8,
    ...overrides,
  };
}

export function makeMatch(overrides: Partial<MatchOverview> = {}): MatchOverview {
  return {
    cluster: 'SPEAKER_00',
    match_id: null,
    person_id: null,
    person_name: null,
    face_track_id: null,
    score: 0,
    margin: 0,
    method: '',
    confirmed: false,
    turn_count: 1,
    duration_s: 10,
    voiceprint: false,
    ...overrides,
  };
}

export function makeVoiceprint(overrides: Partial<Voiceprint> = {}): Voiceprint {
  return {
    id: 'print-1',
    model: 'voice-v1',
    quality: 0.9,
    episode_id: EPISODE_ID,
    created_at: '2026-01-01T00:00:00Z',
    ...overrides,
  };
}

export function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    id: 'job-1',
    episode_id: EPISODE_ID,
    kind: 'analyze_episode',
    status: 'succeeded',
    progress: 1,
    message: '',
    log_path: '',
    created_at: '2026-01-01T00:00:00Z',
    started_at: null,
    finished_at: null,
    ...overrides,
  };
}

export function makeSubject(overrides: Partial<Subject> = {}): Subject {
  return {
    cluster: 'SPEAKER_00',
    code: 'SUBJECT 01',
    turns: [],
    turnCount: 0,
    durationS: 0,
    firstS: 0,
    lastS: 0,
    personId: null,
    personName: null,
    faceTrackId: null,
    score: 0,
    margin: 0,
    method: '',
    confirmed: false,
    voiceprint: false,
    micSourceId: null,
    suggested: false,
    ...overrides,
  };
}
