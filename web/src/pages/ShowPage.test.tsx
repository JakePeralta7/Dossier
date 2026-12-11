import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { ShowPage, editorUrl } from './ShowPage';
import { serveShowResourcesApi } from '../test/resources-api';
import { server } from '../test/server';
import { EPISODE_ID, SHOW_ID, makeResource } from '../test/fixtures';

/** Mock the dialog's best-effort operator fetch plus the storage-root list. */
function serveUploadCap({ operatorFails = false }: { operatorFails?: boolean } = {}) {
  const state = { operatorRequested: false };
  server.use(
    http.get('/api/storage/roots', () => HttpResponse.json([])),
    http.get('/api/settings/operator', () => {
      state.operatorRequested = true;
      if (operatorFails) {
        return HttpResponse.json(
          { code: 'HTTPError', detail: 'operator unavailable' },
          { status: 503 },
        );
      }
      return HttpResponse.json({
        upload_max_bytes: 16 * 1024 ** 3,
        upload_max_files: 42,
      });
    }),
  );
  return state;
}

function renderShowPage() {
  return render(
    <MemoryRouter initialEntries={[`/shows/${SHOW_ID}`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/shows/:id" element={<ShowPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

describe('ShowPage tabs', () => {
  it('switches to Resources and back without losing the episodes content', async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    renderShowPage();

    expect(await screen.findByText('Pilot')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'Resources' }));
    expect(await screen.findByText('No resources yet')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Episodes' }));
    expect(screen.getByText('Pilot')).toBeVisible();
  });

  it('lists resources by kind and filters archived ones', async () => {
    const user = userEvent.setup();
    serveShowResourcesApi({
      resources: [
        makeResource({ id: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', name: 'Brand Serif' }),
        makeResource({
          id: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
          name: 'Logo',
          kind: 'brand',
          filename: 'logo.png',
          mime: 'image/png',
        }),
        makeResource({
          id: 'cccccccc-cccc-4ccc-8ccc-cccccccccccc',
          name: 'Boom',
          kind: 'sfx',
          filename: 'boom.wav',
          mime: 'audio/wav',
          archived_at: '2026-02-01T00:00:00Z',
        }),
      ],
    });
    renderShowPage();
    await screen.findByText('Pilot');

    await user.click(screen.getByRole('tab', { name: 'Resources' }));
    expect(await screen.findByText('Brand Serif')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Brand (1)' }));
    expect(screen.getByText('Logo')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'SFX (0)' }));
    expect(screen.queryByText('Boom')).not.toBeInTheDocument();

    await user.click(screen.getByRole('switch', { name: 'Include archived' }));
    expect(await screen.findByText('Boom')).toBeInTheDocument();
  });

  it('shows the onboarding empty state when the catalog is empty', async () => {
    const user = userEvent.setup();
    serveShowResourcesApi({ resources: [] });
    renderShowPage();
    await screen.findByText('Pilot');

    await user.click(screen.getByRole('tab', { name: 'Resources' }));

    expect(await screen.findByText('No resources yet')).toBeInTheDocument();
    expect(
      screen.getByText(/Dossier ships no default fonts, end cards, brand images or SFX/),
    ).toBeInTheDocument();
  });

  it('links each episode to the FilmCraft host page on port 8001', async () => {
    serveShowResourcesApi();
    renderShowPage();
    await screen.findByText('Pilot');

    const link = screen.getByRole('link', { name: /open in editor/i });
    expect(link).toHaveAttribute(
      'href',
      `http://localhost:8001/host/?episode=${EPISODE_ID}`,
    );
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
  });

  it('shows the upload cap hint in the new-episode dialog', async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    serveUploadCap();
    renderShowPage();
    await screen.findByText('Pilot');

    await user.click(screen.getByRole('button', { name: /new episode/i }));

    expect(await screen.findByText(/16\.0 GiB/)).toBeVisible();
    expect(screen.getByText(/42 files\./)).toBeVisible();
    // The folder-layout hint stays beside the cap hint.
    expect(screen.getByText('angles/')).toBeVisible();
    expect(screen.getByText('audio/')).toBeVisible();
  });

  it('hides the upload cap hint when operator settings fail to load', async () => {
    const user = userEvent.setup();
    serveShowResourcesApi();
    const state = serveUploadCap({ operatorFails: true });
    renderShowPage();
    await screen.findByText('Pilot');

    await user.click(screen.getByRole('button', { name: /new episode/i }));

    await waitFor(() => expect(state.operatorRequested).toBe(true));
    expect(screen.getByRole('button', { name: /choose files/i })).toBeVisible();
    expect(screen.queryByText(/GiB/)).not.toBeInTheDocument();
  });

  it('brackets an IPv6 host exactly once', () => {
    expect(editorUrl(EPISODE_ID, '[::1]')).toBe(
      `http://[::1]:8001/host/?episode=${EPISODE_ID}`,
    );
    expect(editorUrl(EPISODE_ID, '::1')).toBe(
      `http://[::1]:8001/host/?episode=${EPISODE_ID}`,
    );
    expect(editorUrl(EPISODE_ID, 'dossier.local')).toBe(
      `http://dossier.local:8001/host/?episode=${EPISODE_ID}`,
    );
  });
});
