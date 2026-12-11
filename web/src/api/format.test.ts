import { describe, expect, it } from 'vitest';
import {
  faceLabel,
  formatDateTime,
  formatDuration,
  formatTimestamp,
  isEpisodeUuid,
  jobKindLabel,
  jobStatusLabel,
  sourceDetail,
  sourceKindLabel,
  speakerLabel,
} from './format';
import { makeSource } from '../test/fixtures';

describe('isEpisodeUuid', () => {
  it('accepts hyphenated, braced and dashless UUID spellings', () => {
    expect(isEpisodeUuid('123e4567-e89b-12d3-a456-426614174000')).toBe(true);
    expect(isEpisodeUuid('{123e4567-e89b-12d3-a456-426614174000}')).toBe(true);
    expect(isEpisodeUuid('123e4567e89b12d3a456426614174000')).toBe(true);
    expect(isEpisodeUuid('123E4567-E89B-12D3-A456-426614174000')).toBe(true);
  });

  it('rejects non-UUID values', () => {
    expect(isEpisodeUuid('not-a-uuid')).toBe(false);
    expect(isEpisodeUuid('')).toBe(false);
    expect(isEpisodeUuid('123e4567e89b12d3a45642661417400')).toBe(false);
    expect(isEpisodeUuid('{123e4567-e89b-12d3-a456-426614174000')).toBe(false);
  });
});

describe('formatTimestamp', () => {
  it('formats sub-hour episode time as m:ss, flooring fractional seconds', () => {
    expect(formatTimestamp(0)).toBe('0:00');
    expect(formatTimestamp(2)).toBe('0:02');
    expect(formatTimestamp(10)).toBe('0:10');
    expect(formatTimestamp(65)).toBe('1:05');
    expect(formatTimestamp(59.9)).toBe('0:59');
  });

  it('rolls over to h:mm:ss at an hour', () => {
    expect(formatTimestamp(3600)).toBe('1:00:00');
    expect(formatTimestamp(3661)).toBe('1:01:01');
  });

  it('renders invalid input as an em dash', () => {
    expect(formatTimestamp(-1)).toBe('—');
    expect(formatTimestamp(Number.NaN)).toBe('—');
    expect(formatTimestamp(Number.POSITIVE_INFINITY)).toBe('—');
  });
});

describe('formatDuration', () => {
  it('formats sub-minute, minute and hour durations', () => {
    expect(formatDuration(5)).toBe('5s');
    expect(formatDuration(59)).toBe('59s');
    expect(formatDuration(65)).toBe('1:05');
    expect(formatDuration(3600)).toBe('1:00:00');
    expect(formatDuration(3661)).toBe('1:01:01');
    expect(formatDuration(7325)).toBe('2:02:05');
  });

  it('rounds fractional seconds before formatting', () => {
    expect(formatDuration(59.6)).toBe('1:00');
    expect(formatDuration(3599.6)).toBe('1:00:00');
  });

  it('renders absent or invalid input as an em dash', () => {
    expect(formatDuration(null)).toBe('—');
    expect(formatDuration(undefined)).toBe('—');
    expect(formatDuration(0)).toBe('—');
    expect(formatDuration(-5)).toBe('—');
    expect(formatDuration(Number.NaN)).toBe('—');
    expect(formatDuration(Number.POSITIVE_INFINITY)).toBe('—');
  });
});

describe('speakerLabel', () => {
  it('title-cases microphone keys and numbers generic clusters', () => {
    expect(speakerLabel('mic:host-mic')).toBe('Host Mic');
    expect(speakerLabel('S0')).toBe('Speaker 1');
    expect(speakerLabel('S12')).toBe('Speaker 13');
  });

  it('falls back to Unknown speaker instead of leaking the raw cluster', () => {
    expect(speakerLabel('SPEAKER_00')).toBe('Unknown speaker');
    expect(speakerLabel('')).toBe('Unknown speaker');
    expect(speakerLabel('mic:')).toBe('Unknown speaker');
  });
});

describe('faceLabel', () => {
  it('numbers face clusters from their trailing :c<n> index', () => {
    expect(faceLabel('cam1:c0')).toBe('Face 1');
    expect(faceLabel('cam1:c1')).toBe('Face 2');
    expect(faceLabel('wide:c12')).toBe('Face 13');
  });

  it('falls back to Face track when the cluster has no face number', () => {
    expect(faceLabel('FACE_00')).toBe('Face track');
    expect(faceLabel('')).toBe('Face track');
    expect(faceLabel('cam1')).toBe('Face track');
  });
});

describe('jobKindLabel', () => {
  it('humanises known backend job kinds', () => {
    expect(jobKindLabel('analyze_episode')).toBe('Analyze episode');
    expect(jobKindLabel('detect_faces')).toBe('Detect faces');
    expect(jobKindLabel('diarize_episode')).toBe('Diarize episode');
    expect(jobKindLabel('embed_voices')).toBe('Embed voices');
    expect(jobKindLabel('filmcraft_build')).toBe('Build edit project');
    expect(jobKindLabel('gc_resources')).toBe('Clean up unused resources');
    expect(jobKindLabel('export_pensieve')).toBe('Export to Pensieve');
    expect(jobKindLabel('train_voice')).toBe('Train voice model');
    expect(jobKindLabel('eval_run')).toBe('Evaluate model');
  });

  it('falls back to a generic label for unknown kinds', () => {
    expect(jobKindLabel('mystery_task')).toBe('Job');
    expect(jobKindLabel('')).toBe('Job');
  });
});

describe('jobStatusLabel', () => {
  it('humanises known job statuses', () => {
    expect(jobStatusLabel('queued')).toBe('Queued');
    expect(jobStatusLabel('running')).toBe('Running');
    expect(jobStatusLabel('succeeded')).toBe('Done');
    expect(jobStatusLabel('failed')).toBe('Failed');
    expect(jobStatusLabel('cancelled')).toBe('Cancelled');
  });

  it('falls back to Unknown for unknown statuses', () => {
    expect(jobStatusLabel('paused')).toBe('Unknown');
  });
});

describe('sourceKindLabel', () => {
  it('humanises known source kinds', () => {
    expect(sourceKindLabel('angle')).toBe('Angle');
    expect(sourceKindLabel('mic')).toBe('Microphone');
    expect(sourceKindLabel('mixed')).toBe('Mixed');
  });

  it('falls back to a generic label for unknown kinds', () => {
    expect(sourceKindLabel('webcam')).toBe('Source');
  });
});

describe('sourceDetail', () => {
  it('omits the stream index for microphone sources', () => {
    const detail = sourceDetail(makeSource({ stream_index: 2, channels: 2 }));
    expect(detail).toBe('48.0 kHz · 2 channels');
    expect(detail).not.toContain('stream');
  });

  it('spells a single channel out as 1 channel', () => {
    expect(sourceDetail(makeSource({ channels: 1 }))).toBe('48.0 kHz · 1 channel');
  });

  it('uses the human source-kind label as the fallback', () => {
    expect(
      sourceDetail(
        makeSource({ kind: 'mixed', sample_rate: null, width: null, height: null }),
      ),
    ).toBe('Mixed');
  });
});

describe('formatDateTime', () => {
  it('formats a valid ISO value with the locale string', () => {
    expect(formatDateTime('2026-01-02T03:04:05Z')).toBe(
      new Date('2026-01-02T03:04:05Z').toLocaleString(),
    );
  });

  it('returns null for absent or invalid values', () => {
    expect(formatDateTime(null)).toBeNull();
    expect(formatDateTime(undefined)).toBeNull();
    expect(formatDateTime('')).toBeNull();
    expect(formatDateTime('not-a-date')).toBeNull();
  });
});
