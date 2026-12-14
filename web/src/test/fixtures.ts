import type {
  CarryoverPreview,
  CarryoverPreviewRow,
  ClusterSuggestion,
  EditSession,
  EpisodeDetail,
  EpisodeStats,
  FaceCluster,
  FaceClusterSuggestion,
  FaceClusters,
  FaceConflict,
  Faceprint,
  FaceSuggestion,
  FaceTrack,
  IdentityCandidate,
  IdentitySuggestions,
  Job,
  MatchOverview,
  Person,
  PersonDetail,
  PersonStats,
  Resource,
  RollupStats,
  Season,
  ShowDetail,
  Source,
  SpeakerTurn,
  Voiceprint,
} from "../api/types";
import type { Subject } from "../features/review/types";

export const EPISODE_ID = "11111111-1111-4111-8111-111111111111";
export const SHOW_ID = "22222222-2222-4222-8222-222222222222";
export const PERSON_ID = "33333333-3333-4333-8333-333333333333";
export const FACE_ID = "44444444-4444-4444-8444-444444444444";
export const RESOURCE_ID = "66666666-6666-4666-8666-666666666666";
export const SEASON_ID = "55555555-5555-4555-8555-555555555555";
export const SEASON2_ID = "77777777-7777-4777-8777-777777777777";
export const NEW_EPISODE_ID = "88888888-8888-4888-8888-888888888888";

export function makeSource(overrides: Partial<Source> = {}): Source {
  return {
    id: "source-mic",
    kind: "mic",
    key: "host",
    path: "audio/host.wav",
    role: "",
    stream_index: null,
    sha256: "source-sha",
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
    show_name: "Late Night",
    season_id: null,
    season_name: null,
    title: "Pilot",
    source_hash: null,
    duration_s: 600,
    status: "ready",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-02T00:00:00Z",
    already_existed: false,
    sources: [makeSource()],
    ...overrides,
  };
}

export function makeSeason(overrides: Partial<Season> = {}): Season {
  return {
    id: SEASON_ID,
    show_id: SHOW_ID,
    name: "Season 1",
    episode_count: 0,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

export function makeShow(overrides: Partial<ShowDetail> = {}): ShowDetail {
  return {
    id: SHOW_ID,
    name: "Late Night",
    language: "en",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    people: [],
    ...overrides,
  };
}

export function makePerson(overrides: Partial<Person> = {}): Person {
  return {
    id: PERSON_ID,
    show_id: SHOW_ID,
    name: "Moran",
    role: "host",
    aliases: [],
    mics: [],
    consent: {},
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

export function makePersonDetail(overrides: Partial<PersonDetail> = {}): PersonDetail {
  return {
    ...makePerson(),
    voiceprints: [],
    faceprints: [],
    seats: [],
    mics: [],
    ...overrides,
  };
}

export function makePersonStats(overrides: Partial<PersonStats> = {}): PersonStats {
  return {
    person_id: PERSON_ID,
    person_name: "Moran",
    speaking_s: 600,
    speaking_share_pct: 60,
    turn_count: 12,
    mean_turn_s: 50,
    median_turn_s: 40,
    words: 900,
    words_per_minute: 150,
    segment_s: 360,
    longest_monologue_s: 120,
    screen_s: 600,
    screen_pct_runtime: 100,
    speaking_visible_s: 600,
    speaking_visible_share_pct: 100,
    interruptions: 2,
    interruption_attempts: 10,
    successful_interruption_rate: 0.2,
    backchannels: 3,
    appearances_speaking: 1,
    appearances_visible: 1,
    cleared: true,
    clearance_missing: [],
    clusters_total: 1,
    clusters_cleared: 1,
    audit: null,
    ...overrides,
  };
}

export function makeEpisodeStats(overrides: Partial<EpisodeStats> = {}): EpisodeStats {
  return {
    episode_id: EPISODE_ID,
    show_id: SHOW_ID,
    season_id: SEASON_ID,
    runtime_s: 600,
    cast_size: 1,
    total_speaking_s: 600,
    speech_s: 600,
    overlapped_s: 0,
    overlapped_pct_runtime: 0,
    silence_s: 0,
    silence_ratio: 0,
    pairwise: [],
    median_response_latency_s: null,
    response_latency_count: 0,
    longest_pause_s: 0,
    persons: [makePersonStats()],
    coverage: {
      segments_total: 10,
      segments_attributed: 10,
      segments_attributed_pct: 100,
      segment_duration_s: 360,
      segment_duration_attributed_s: 360,
      segment_duration_attributed_pct: 100,
      turns_total: 12,
      turns_attributed: 12,
      turns_attributed_pct: 100,
      unattributed_s: 0,
      unattributed_segment_s: 0,
      asd_available: false,
      asd_scored_share_pct: 0,
      asd_chunked_entries: 0,
      asd_legacy_entries: 0,
      asd_frame_s: 0,
      unassigned_face_clusters: 0,
      transcript_available: true,
      mean_speaker_confidence: 0.5,
    },
    ...overrides,
  };
}

export function makeRollupStats(overrides: Partial<RollupStats> = {}): RollupStats {
  return {
    scope: "show",
    show_id: SHOW_ID,
    season_id: null,
    episode_count: 1,
    runtime_s: 600,
    cast_sizes: [1],
    cast_size_mean: 1,
    total_speaking_s: 600,
    speech_s: 600,
    overlapped_s: 0,
    overlapped_pct_runtime: 0,
    silence_s: 0,
    silence_ratio: 0,
    pairwise: [],
    median_response_latency_s: null,
    response_latency_count: 0,
    longest_pause_s: 0,
    audit_flag_episodes: 0,
    persons: [makePersonStats({ cleared: null })],
    coverage: makeEpisodeStats().coverage,
    ...overrides,
  };
}

export function makeTurn(overrides: Partial<SpeakerTurn> = {}): SpeakerTurn {
  return {
    id: "turn-1",
    episode_id: EPISODE_ID,
    cluster: "SPEAKER_00",
    start_s: 0,
    end_s: 10,
    origin: "diarization",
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
    source_id: "source-mic",
    start_s: 0,
    end_s: 10,
    cx: 0.5,
    cy: 0.5,
    w: 0.2,
    h: 0.2,
    cluster: "FACE_00",
    quality: 0.8,
    ...overrides,
  };
}

export function makeMatch(overrides: Partial<MatchOverview> = {}): MatchOverview {
  return {
    cluster: "SPEAKER_00",
    match_id: null,
    person_id: null,
    person_name: null,
    face_track_id: null,
    score: 0,
    margin: 0,
    method: "",
    confirmed: false,
    turn_count: 1,
    duration_s: 10,
    voiceprint: false,
    face: false,
    mic_key: null,
    ...overrides,
  };
}

export const TEMPLATE_EPISODE_ID = "12121212-1212-4121-8121-121212121212";

export function makeCarryoverPreviewRow(
  overrides: Partial<CarryoverPreviewRow> = {},
): CarryoverPreviewRow {
  return {
    cluster: "mic:host",
    mic_key: "host",
    stream_index: 1,
    container: "ep11_all.mov",
    proposed_person_id: PERSON_ID,
    proposed_person_name: "Moran",
    template_person_id: PERSON_ID,
    template_person_name: "Moran",
    title_person_id: PERSON_ID,
    title_person_name: "Moran",
    tier: "agree",
    reason: "Template episode and mic title agree on this semantic mic key.",
    precheckable: true,
    turn_count: 12,
    duration_s: 600,
    template_episode_id: TEMPLATE_EPISODE_ID,
    ...overrides,
  };
}

export function makeCarryoverPreview(overrides: Partial<CarryoverPreview> = {}): CarryoverPreview {
  return {
    episode_id: EPISODE_ID,
    template_episode_id: TEMPLATE_EPISODE_ID,
    template_episode_title: "Episode 10",
    rows: [makeCarryoverPreviewRow()],
    ...overrides,
  };
}

export const FACE_TRACK_2_ID = "45454545-4545-4545-8545-454545454545";

export function makeFaceCluster(overrides: Partial<FaceCluster> = {}): FaceCluster {
  return {
    key: "fc1",
    track_ids: [FACE_ID],
    representative_track_id: FACE_ID,
    person_id: null,
    person_name: null,
    confirmed: false,
    mixed: false,
    embedding_ready: true,
    source_keys: ["host"],
    ...overrides,
  };
}

export function makeFaceClusterSuggestion(
  overrides: Partial<FaceClusterSuggestion> = {},
): FaceClusterSuggestion {
  return {
    left_key: "fc1",
    right_key: "fc2",
    avg_cos: 0.72,
    min_cos: 0.66,
    reasons: ["same seat on both cameras"],
    ...overrides,
  };
}

export function makeFaceConflict(overrides: Partial<FaceConflict> = {}): FaceConflict {
  return {
    track_ids: [FACE_ID, FACE_TRACK_2_ID],
    ...overrides,
  };
}

export function makeFaceClusters(overrides: Partial<FaceClusters> = {}): FaceClusters {
  return {
    clusters: [makeFaceCluster()],
    suggestions: [],
    conflicts: [],
    excluded_track_ids: [],
    ...overrides,
  };
}

export function makeVoiceprint(overrides: Partial<Voiceprint> = {}): Voiceprint {
  return {
    id: "print-1",
    model: "voice-v1",
    quality: 0.9,
    episode_id: EPISODE_ID,
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

export function makeFaceprint(overrides: Partial<Faceprint> = {}): Faceprint {
  return {
    id: "faceprint-1",
    model: "face-v1",
    quality: 0.85,
    episode_id: EPISODE_ID,
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

export function makeResource(overrides: Partial<Resource> = {}): Resource {
  return {
    id: RESOURCE_ID,
    show_id: SHOW_ID,
    kind: "font",
    name: "Brand Serif",
    filename: "brand-serif.ttf",
    mime: "font/ttf",
    size_bytes: 2048,
    sha256: "a".repeat(64),
    metadata: {},
    archived_at: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

export function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    id: "job-1",
    episode_id: EPISODE_ID,
    kind: "analyze_episode",
    status: "succeeded",
    progress: 1,
    message: "",
    params: {},
    created_at: "2026-01-01T00:00:00Z",
    started_at: null,
    finished_at: null,
    ...overrides,
  };
}

export function makeEditSession(overrides: Partial<EditSession> = {}): EditSession {
  return {
    token: "test-token",
    expires_at: "2026-01-02T00:00:00Z",
    base_revision: 3,
    project: {
      url: `/api/episodes/${EPISODE_ID}/edit/project?browser=1`,
      etag: '"rev-3"',
    },
    media: [
      {
        name: "a.mp4",
        url: `/api/episodes/${EPISODE_ID}/edit/media/a.mp4`,
        kind: "video",
      },
      {
        name: "b.wav",
        url: `/api/episodes/${EPISODE_ID}/edit/media/b.wav`,
        kind: "audio",
      },
    ],
    resources: [
      {
        name: "logo.png",
        url: `/api/episodes/${EPISODE_ID}/edit/resources/logo.png`,
        kind: "image",
        id: RESOURCE_ID,
      },
    ],
    ...overrides,
  };
}

export function makeSubject(overrides: Partial<Subject> = {}): Subject {
  return {
    cluster: "SPEAKER_00",
    code: "SUBJECT 01",
    turns: [],
    turnCount: 0,
    durationS: 0,
    firstS: 0,
    lastS: 0,
    personId: null,
    personName: null,
    faceTrackId: null,
    face: false,
    micKey: null,
    score: 0,
    margin: 0,
    method: "",
    confirmed: false,
    voiceprint: false,
    micSourceId: null,
    suggested: false,
    ...overrides,
  };
}

export function makeIdentityCandidate(
  overrides: Partial<IdentityCandidate> = {},
): IdentityCandidate {
  return {
    person_id: PERSON_ID,
    person_name: "Moran",
    score: 0.8,
    margin: 0.12,
    accepted: false,
    evidence: "voice",
    ...overrides,
  };
}

export function makeFaceSuggestion(overrides: Partial<FaceSuggestion> = {}): FaceSuggestion {
  return {
    face_track_id: FACE_ID,
    cluster: "FACE_00",
    start_s: 65,
    end_s: 72,
    quality: 0.82,
    candidates: [makeIdentityCandidate({ evidence: "face" })],
    ...overrides,
  };
}

export function makeClusterSuggestion(
  overrides: Partial<ClusterSuggestion> = {},
): ClusterSuggestion {
  return {
    cluster: "SPEAKER_00",
    voice_quality: 0.75,
    voice_candidates: [makeIdentityCandidate()],
    face_suggestions: [makeFaceSuggestion()],
    ...overrides,
  };
}

export function makeIdentitySuggestions(
  overrides: Partial<IdentitySuggestions> = {},
): IdentitySuggestions {
  return {
    episode_id: EPISODE_ID,
    match_floor: 0.65,
    match_margin: 0.1,
    threshold_source: "settings",
    face_match_floor: 0.65,
    face_match_margin: 0.1,
    face_threshold_source: "settings",
    clusters: [makeClusterSuggestion()],
    skipped: [],
    ...overrides,
  };
}
