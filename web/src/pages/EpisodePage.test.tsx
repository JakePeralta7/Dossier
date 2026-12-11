import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { EpisodePage } from './EpisodePage';
import { EPISODE_ID, makeEpisode, makeJob } from '../test/fixtures';
import { server } from '../test/server';
import type { Job } from '../api/types';

interface ExportCall {
  episodeId: string;
  body: unknown;
}

function serveEpisodeApi({
  jobs = [],
  exportFails = false,
}: { jobs?: Job[]; exportFails?: boolean } = {}) {
  const liveJobs = [...jobs];
  const exports: ExportCall[] = [];

  server.use(
    http.get('/api/episodes/:id', () => HttpResponse.json(makeEpisode())),
    http.get('/api/episodes/:id/tracks', () =>
      HttpResponse.json({ items: [], total: 0, limit: 500, offset: 0 }),
    ),
    http.get('/api/episodes/:id/turns', () =>
      HttpResponse.json({ items: [], total: 0, limit: 500, offset: 0 }),
    ),
    http.get('/api/jobs', () =>
      HttpResponse.json({
        items: liveJobs,
        total: liveJobs.length,
        limit: 100,
        offset: 0,
      }),
    ),
    http.post('/api/episodes/:id/export', async ({ params, request }) => {
      exports.push({
        episodeId: String(params.id),
        body: await request.json(),
      });
      if (exportFails) {
        return HttpResponse.json(
          { code: 'Conflict', detail: 'export exploded' },
          { status: 409 },
        );
      }
      const job = makeJob({
        id: 'export-job-1',
        kind: 'export_labels',
        status: 'queued',
        progress: 0,
        episode_id: String(params.id),
      });
      liveJobs.unshift(job);
      return HttpResponse.json(job);
    }),
  );

  return { exports };
}

function renderEpisodePage() {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id" element={<EpisodePage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

async function waitForEpisode() {
  await screen.findByRole('heading', { name: 'Pilot' });
}

describe('EpisodePage header actions', () => {
  it('links to the editor with the ShowPage href construction beside Review lineup', async () => {
    serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    const editor = screen.getByRole('link', { name: /open in editor/i });
    expect(editor).toHaveAttribute(
      'href',
      `http://localhost:8001/host/?episode=${EPISODE_ID}`,
    );
    expect(editor).toHaveAttribute('target', '_blank');
    expect(editor).toHaveAttribute('rel', 'noopener noreferrer');
    expect(
      screen.getByRole('link', { name: /review lineup/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /export labels/i }),
    ).toBeEnabled();
  });

  it('exports labels for the episode and disables while the queued job is listed', async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi();
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole('button', { name: /export labels/i }));

    await waitFor(() => expect(state.exports).toHaveLength(1));
    expect(state.exports).toEqual([{ episodeId: EPISODE_ID, body: {} }]);
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: /export labels/i }),
      ).toBeDisabled(),
    );
  });

  it('disables Export labels while an export_labels job is running', async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: 'export-job-running',
          kind: 'export_labels',
          status: 'running',
          progress: 0.5,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: /export labels/i }),
      ).toBeDisabled(),
    );
  });

  it('keeps Export labels enabled after a finished export job', async () => {
    serveEpisodeApi({
      jobs: [
        makeJob({
          id: 'export-job-done',
          kind: 'export_labels',
          status: 'succeeded',
          progress: 1,
        }),
      ],
    });
    renderEpisodePage();
    await waitForEpisode();

    expect(
      screen.getByRole('button', { name: /export labels/i }),
    ).toBeEnabled();
  });

  it('shows the export failure inline', async () => {
    const user = userEvent.setup();
    const state = serveEpisodeApi({ exportFails: true });
    renderEpisodePage();
    await waitForEpisode();

    await user.click(screen.getByRole('button', { name: /export labels/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'export exploded',
    );
    expect(state.exports).toEqual([{ episodeId: EPISODE_ID, body: {} }]);
    expect(
      screen.getByRole('button', { name: /export labels/i }),
    ).toBeEnabled();
  });
});
