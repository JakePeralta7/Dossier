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
  it('renders API, database and queue state from /readyz', async () => {
    serveDashboard();
    renderDashboard();

    expect(await screen.findByText('API ok · database ok · queue ok')).toBeVisible();
    expect(await screen.findByText('Pilot')).toBeVisible();
  });

  it('names the failing check when readiness is degraded', async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: {
        status: 'degraded',
        checks: { database: 'ok', valkey: 'unavailable' },
      },
    });
    renderDashboard();

    expect(
      await screen.findByText('API degraded · database ok · queue unavailable'),
    ).toBeVisible();
    expect(await screen.findByText('Pilot')).toBeVisible();
  });

  it('shows status unavailable muted without breaking dashboard data', async () => {
    serveDashboard({
      readyStatus: 503,
      readyBody: { setup_complete: false },
    });
    renderDashboard();

    expect(await screen.findByText('Status unavailable')).toBeVisible();
    // Dashboard data still loads independently of the health fetch.
    expect(await screen.findByText('Pilot')).toBeVisible();
    expect(screen.getByText(/Late Night/)).toBeVisible();
  });
});
