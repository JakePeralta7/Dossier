import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { MappingPage } from './MappingPage';
import { CLEARED_MATCH, serveReviewApi } from '../test/review-api';
import { EPISODE_ID, makeMatch, makeTurn } from '../test/fixtures';
import { server } from '../test/server';

function renderReviewPage() {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/mapping`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id/mapping" element={<MappingPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
}

function queue(): HTMLElement {
  return screen.getByRole('listbox', { name: 'Subject queue' });
}

function personPicker(): HTMLElement {
  return screen.getByRole('combobox', { name: 'Person' });
}

async function selectPerson(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(personPicker());
  const list = screen.getByRole('listbox', { name: 'Person' });
  await user.click(within(list).getByRole('option', { name: new RegExp(name) }));
}

async function waitForCase() {
  await screen.findByRole('heading', { name: 'Identity review' });
  await screen.findByRole('listbox', { name: 'Subject queue' });
  await within(queue()).findByRole('option', { name: /SUBJECT 01/ });
}

describe('MappingPage saves and drafts', () => {
  it('writes once for one save action even when the stamp is clicked twice', async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
      ],
      writeDelayMs: 100,
    });
    renderReviewPage();
    await waitForCase();

    // The first subject is the only one, already fully evidenced: stamp it.
    await user.dblClick(screen.getByRole('button', { name: 'Stamp identity' }));

    await waitFor(() => expect(api.writes).toBe(1));
    await waitFor(() =>
      expect(
        screen.getByRole('status', { name: 'Review updates' }),
      ).toHaveTextContent('Moran stamped.'),
    );
    // The guard held after the in-flight write settled too.
    expect(api.writes).toBe(1);
  });

  it('keeps a pending draft across selection changes and a write-triggered reload', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [
        makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 }),
        CLEARED_MATCH,
      ],
    });
    renderReviewPage();
    await waitForCase();

    // Edit subject 01's person without saving.
    await selectPerson(user, 'Moran');
    expect(personPicker()).toHaveTextContent('Moran');

    // A plain re-render (switch subject and back) keeps the draft.
    const subjectOne = within(queue()).getByRole('option', { name: /SUBJECT 01/ });
    await user.click(within(queue()).getByRole('option', { name: /SUBJECT 02/ }));
    await user.click(subjectOne);
    expect(personPicker()).toHaveTextContent('Moran');

    // Stamping subject 02 reloads the case file; the preserve guard must keep
    // subject 01's unsaved draft, including its edited person.
    await user.click(within(queue()).getByRole('option', { name: /SUBJECT 02/ }));
    await user.click(screen.getByRole('button', { name: 'Stamp identity' }));

    await waitFor(() =>
      expect(
        within(queue()).getByRole('option', { name: /SUBJECT 01/ }),
      ).toHaveAttribute('aria-selected', 'true'),
    );
    expect(personPicker()).toHaveTextContent('Moran');
  });

  it('announces a failed stamp in the polite region with the API detail', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
      ],
    });
    server.use(
      http.post('/api/episodes/:id/match', () =>
        HttpResponse.json(
          { code: 'Conflict', detail: 'the match is locked' },
          { status: 409 },
        ),
      ),
    );
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole('button', { name: 'Stamp identity' }));

    await waitFor(() =>
      expect(
        screen.getByRole('status', { name: 'Review updates' }),
      ).toHaveTextContent('Stamp failed for Moran: the match is locked'),
    );
    expect(screen.getByText('the match is locked')).toBeInTheDocument();
  });

  it('re-announces an identical consecutive failure in the polite region', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
      ],
    });
    server.use(
      http.post('/api/episodes/:id/match', () =>
        HttpResponse.json(
          { code: 'Conflict', detail: 'the match is locked' },
          { status: 409 },
        ),
      ),
    );
    renderReviewPage();
    await waitForCase();

    const region = screen.getByRole('status', { name: 'Review updates' });

    await user.click(screen.getByRole('button', { name: 'Stamp identity' }));
    await waitFor(() =>
      expect(region).toHaveTextContent(
        'Stamp failed for Moran: the match is locked',
      ),
    );
    const firstAnnouncement = region.firstElementChild;
    expect(firstAnnouncement).not.toBeNull();

    // The same 409 twice must render a fresh live-region node: React would
    // otherwise bail out on the identical state value and stay silent.
    await user.click(screen.getByRole('button', { name: 'Stamp identity' }));
    await waitFor(() =>
      expect(region.firstElementChild).not.toBe(firstAnnouncement),
    );
    expect(region).toHaveTextContent('Stamp failed for Moran: the match is locked');
  });
});
