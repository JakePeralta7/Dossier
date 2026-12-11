import { render, screen } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { DashboardPage } from './DashboardPage';
import { server } from '../test/server';
import { makeEpisode, makeShow } from '../test/fixtures';

function serveDashboard({
  readyStatus = 200,
  readyBody = {
    status: 'ok',
    checks: { database: 'ok', valkey: 'ok' },
  },
}: {
  readyStatus?: number;
  readyBody?: Record<string, unknown>;
} = {}) {
  const show = makeShow();
  const episode = makeEpisode();
  server.use(
    http.get('/readyz', () => HttpResponse.json(readyBody, { status: readyStatus })),
    http.get('/api/shows', () =>
      HttpResponse.json({ items: [show], total: 1, limit: 100, offset: 0 }),
    ),
    http.get('/api/shows/:showId/episodes', () =>
      HttpResponse.json({ items: [episode], total: 1, limit: 5, offset: 0 }),
    ),
    http.get('/api/people', () =>
      HttpResponse.json({ items: [], total: 0, limit: 1, offset: 0 }),
    ),
    http.get('/api/jobs', () =>
      HttpResponse.json({ items: [], total: 0, limit: 6, offset: 0 }),
    ),
  );
}

function renderDashboard() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <ReactRouterUiProvider>
        <DashboardPage />
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe('DashboardPage health strip', () => {
  it('shows no health line when every check is ok', async () => {
    serveDashboard();
    renderDashboard();

    expect(await screen.findByText('Pilot')).toBeVisible();
    expect(screen.queryByText(/database ok|queue ok|API ok/)).not.toBeInTheDocument();
    expect(screen.queryByText(/unavailable/)).not.toBeInTheDocument();
  });

  it('names the failing check in a plain sentence when readiness is degraded', async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: {
        status: 'degraded',
        checks: { database: 'ok', valkey: 'unavailable' },
      },
    });
    renderDashboard();

    expect(
      await screen.findByText('The job queue is unavailable.'),
    ).toBeVisible();
    expect(screen.queryByText(/API degraded/)).not.toBeInTheDocument();
    expect(await screen.findByText('Pilot')).toBeVisible();
  });

  it('shows service status unavailable without breaking dashboard data', async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: { setup_complete: false },
    });
    renderDashboard();

    expect(await screen.findByText('Service status unavailable.')).toBeVisible();
    // Dashboard data still loads independently of the health fetch.
    expect(await screen.findByText('Pilot')).toBeVisible();
    expect(screen.getByText(/Late Night/)).toBeVisible();
  });
});
