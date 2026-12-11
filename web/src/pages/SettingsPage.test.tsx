import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { SettingsPage } from './SettingsPage';
import type { OperatorSettings, SetupStatus } from '../api/types';
import { server } from '../test/server';

const OPERATOR_HINT = 'Set via DOSSIER_* environment variables; restart workers to apply.';

function makeStatus(overrides: Partial<SetupStatus> = {}): SetupStatus {
  return {
    setup_complete: true,
    s3_configured: true,
    s3_endpoint_url: 'https://s3.example.test:9000',
    s3_bucket: 'media-bucket',
    s3_region: 'us-east-1',
    s3_addressing_style: 'path',
    access_key_present: true,
    secret_key_present: true,
    models_state: 'complete',
    models_total: 19,
    models_done: 19,
    models_current: null,
    models_error_code: null,
    ...overrides,
  };
}

function makeOperator(overrides: Partial<OperatorSettings> = {}): OperatorSettings {
  return {
    asr_backend: 'faster-whisper',
    asr_language: null,
    diarizer_backend: 'sherpa-diarizer',
    face_backend: 'yunet-detector',
    face_embed_backend: 'sface-embed',
    voice_backend: 'eres2net-voice',
    asd_backend: 'light-asd',
    include_asd: true,
    vad_backend: 'energy-vad',
    voice_floor: 0.65,
    voice_margin: 0.06,
    face_floor: 0.8,
    face_margin: 0.1,
    voice_asnorm: true,
    voice_qmf_k: 0.25,
    asd_aggregation: 'mean',
    asd_smoothing_frames: 3,
    asd_competition: true,
    asd_tracked_crops: false,
    voice_window_s: 4,
    voice_min_window_s: 1.5,
    voice_max_windows: 24,
    upload_max_bytes: 12345,
    upload_max_files: 7,
    queue_names: 'cpu,gpu:0',
    models_dir: '/data/models',
    ...overrides,
  };
}

function serveSettings({
  status = makeStatus(),
  operator = makeOperator(),
  operatorFails = false,
  downloadedStatus,
}: {
  status?: SetupStatus;
  operator?: OperatorSettings;
  operatorFails?: boolean;
  downloadedStatus?: SetupStatus;
} = {}) {
  server.use(
    // 404 from /setup/status is how a completed setup signals itself.
    http.get('/setup/status', () =>
      HttpResponse.json({ code: 'HTTPError', detail: 'Not Found' }, { status: 404 }),
    ),
    http.get('/api/settings/s3', () => HttpResponse.json(status)),
    http.get('/api/settings/operator', () =>
      operatorFails
        ? HttpResponse.json(
            { code: 'HTTPError', detail: 'operator unavailable' },
            { status: 503 },
          )
        : HttpResponse.json(operator),
    ),
    http.post('/api/settings/download-models', () =>
      HttpResponse.json(downloadedStatus ?? makeStatus()),
    ),
  );
}

function renderSettings() {
  return render(
    <MemoryRouter initialEntries={['/settings']}>
      <ReactRouterUiProvider>
        <SettingsPage />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe('SettingsPage operator facts', () => {
  it('renders the S3 card and every operator section with its hint', async () => {
    serveSettings();
    renderSettings();

    expect(await screen.findByText('Object storage (S3)')).toBeVisible();
    expect(screen.getByText('media-bucket')).toBeVisible();
    // Complete model state is unchanged: count shown, no download button.
    expect(screen.getByText('19 artifacts in bucket')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Download models' })).not.toBeInTheDocument();

    expect(await screen.findByText('Language & speech')).toBeVisible();
    expect(screen.getByText('Matching thresholds')).toBeVisible();
    expect(screen.getByText('Backends')).toBeVisible();
    expect(screen.getByText('Limits & queues')).toBeVisible();
    // One environment-variable hint at page level, not per operator card.
    expect(screen.getByText(OPERATOR_HINT)).toBeVisible();

    // Language & speech (null language renders as auto).
    expect(screen.getByText('faster-whisper')).toBeVisible();
    expect(screen.getByText('auto')).toBeVisible();
    // Matching thresholds.
    expect(screen.getByText('0.65')).toBeVisible();
    expect(screen.getByText('0.8')).toBeVisible();
    expect(screen.getByText('0.1')).toBeVisible();
    // The deleted Voice QMF k row would have shown 0.25.
    expect(screen.queryByText('0.25')).not.toBeInTheDocument();
    expect(
      screen.getByText(/Calibrated model thresholds, when present, override/),
    ).toBeVisible();
    // Backends.
    expect(screen.getByText('yunet-detector')).toBeVisible();
    expect(screen.getByText('sherpa-diarizer')).toBeVisible();
    expect(screen.getByText('light-asd')).toBeVisible();
    expect(screen.getByText('eres2net-voice')).toBeVisible();
    expect(screen.getByText('sface-embed')).toBeVisible();
    expect(screen.getByText('energy-vad')).toBeVisible();
    expect(screen.getByText('mean')).toBeVisible();
    // Limits & queues (the local models directory is not shown).
    expect(screen.queryByText('/data/models')).not.toBeInTheDocument();
    expect(screen.queryByText('Models directory')).not.toBeInTheDocument();
    expect(screen.queryByText('Voice AS-norm')).not.toBeInTheDocument();
    expect(screen.queryByText('Voice QMF k')).not.toBeInTheDocument();
    expect(screen.getByText('12 KB')).toBeVisible();
    expect(screen.queryByText('12345 bytes per upload')).not.toBeInTheDocument();
    expect(screen.getByText('cpu,gpu:0')).toBeVisible();
  });

  it('shows partial bucket state with counts and the download button', async () => {
    const user = userEvent.setup();
    serveSettings({
      status: makeStatus({ models_state: 'partial', models_total: 19, models_done: 3 }),
    });
    renderSettings();

    expect(await screen.findByText('3 of 19 artifacts in bucket')).toBeVisible();
    expect(
      screen.queryByText('No model artifacts detected in the bucket yet.'),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Download models' }));

    expect(await screen.findByText('19 artifacts in bucket')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Download models' })).not.toBeInTheDocument();
  });

  it('does not fetch operator facts when the initial setup load fails', async () => {
    let operatorCalls = 0;
    server.use(
      http.get('/setup/status', () =>
        HttpResponse.json({ code: 'HTTPError', detail: 'status exploded' }, { status: 500 }),
      ),
      http.get('/api/settings/operator', () => {
        operatorCalls += 1;
        return HttpResponse.json(makeOperator());
      }),
    );
    renderSettings();

    expect(await screen.findByText('status exploded')).toBeVisible();
    expect(screen.getByText('Object storage (S3)')).toBeVisible();
    // No second, stacked alert from an operator fetch on a failed load.
    expect(operatorCalls).toBe(0);
    expect(screen.queryByText('Language & speech')).not.toBeInTheDocument();
    expect(screen.getAllByRole('alert')).toHaveLength(1);
  });

  it('keeps the S3 card when the operator facts fail to load', async () => {
    serveSettings({ operatorFails: true });
    renderSettings();

    expect(await screen.findByText('Object storage (S3)')).toBeVisible();
    expect(screen.getByText('media-bucket')).toBeVisible();
    expect(await screen.findByText('operator unavailable')).toBeVisible();
    expect(screen.queryByText('Language & speech')).not.toBeInTheDocument();
    expect(screen.queryByText('Matching thresholds')).not.toBeInTheDocument();
  });
});
