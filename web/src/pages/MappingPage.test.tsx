import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { MappingPage } from './MappingPage';
import { api as dossierApi } from '../api/client';
import { CLEARED_MATCH, serveReviewApi } from '../test/review-api';
import {
  EPISODE_ID,
  FACE_ID,
  makeClusterSuggestion,
  makeFaceSuggestion,
  makeIdentityCandidate,
  makeIdentitySuggestions,
  makeJob,
  makeMatch,
  makePerson,
  makeTurn,
  PERSON_ID,
} from '../test/fixtures';
import { server } from '../test/server';

const DANA_ID = '55555555-5555-4555-8555-555555555555';
const NEXT_EPISODE_ID = '99999999-9999-4999-8999-999999999999';

/** A real navigation so the page sees a new `:id` without remounting. */
function EpisodeLink({ to }: { to: string }) {
  const navigate = useNavigate();
  return <button onClick={() => navigate(to)}>Go to episode</button>;
}

function renderReviewPage(nextEpisodeId?: string) {
  return render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/mapping`]}>
      <ReactRouterUiProvider>
        {nextEpisodeId ? (
          <EpisodeLink to={`/episodes/${nextEpisodeId}/mapping`} />
        ) : null}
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
  // ui-components APG focus carrier: the closed searchable trigger is a
  // button; the input carries role="combobox" only while the popup is open.
  return screen.getByRole('button', { name: 'Person' });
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

describe('MappingPage suggestions', () => {
  const dana = makePerson({ id: DANA_ID, name: 'Dana', role: 'guest' });

  function suggestionsFor(cluster: string) {
    return makeIdentitySuggestions({
      clusters: [
        makeClusterSuggestion({
          cluster,
          voice_candidates: [
            makeIdentityCandidate({
              person_id: DANA_ID,
              person_name: 'Dana',
              score: 0.83,
            }),
          ],
          face_suggestions: [makeFaceSuggestion({ face_track_id: FACE_ID })],
        }),
      ],
    });
  }

  it('Use fills only the draft, writes nothing, and Stamp sends the values', async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [
        makeMatch({
          cluster: 'SPEAKER_01',
          turn_count: 1,
          duration_s: 10,
          voiceprint: true,
        }),
      ],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 0, end_s: 10 }),
      ],
      people: [makePerson(), dana],
      suggestions: suggestionsFor('SPEAKER_01'),
    });
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole('button', { name: /Use Dana/ }));
    expect(personPicker()).toHaveTextContent('Dana');
    expect(api.writes).toBe(0);

    await user.click(screen.getByRole('button', { name: /Use face/ }));
    expect(await screen.findByText('Assigned face')).toBeInTheDocument();
    expect(api.writes).toBe(0);

    const stamp = screen.getByRole('button', { name: 'Stamp identity' });
    await waitFor(() => expect(stamp).toBeEnabled());
    await user.click(stamp);

    await waitFor(() => expect(api.writes).toBe(1));
    expect(api.lastWrite).toEqual({
      cluster: 'SPEAKER_01',
      person_id: DANA_ID,
      face_track_id: FACE_ID,
      confirmed: true,
    });
  });

  it('keeps a dismissal across subject switches for the page session', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [
        makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 }),
        CLEARED_MATCH,
      ],
      turns: [
        makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
      ],
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({ cluster: 'SPEAKER_00' }),
          makeClusterSuggestion({ cluster: 'SPEAKER_01' }),
        ],
      }),
    });
    renderReviewPage();
    await waitForCase();

    expect(
      screen.getByRole('group', { name: 'Suggestions' }),
    ).toBeInTheDocument();
    await user.click(
      screen.getByRole('button', {
        name: 'Dismiss suggestions for SUBJECT 01',
      }),
    );
    expect(
      screen.queryByRole('group', { name: 'Suggestions' }),
    ).not.toBeInTheDocument();

    await user.click(
      within(queue()).getByRole('option', { name: /SUBJECT 02/ }),
    );
    expect(
      screen.getByRole('group', { name: 'Suggestions' }),
    ).toBeInTheDocument();

    await user.click(
      within(queue()).getByRole('option', { name: /SUBJECT 01/ }),
    );
    expect(
      screen.queryByRole('group', { name: 'Suggestions' }),
    ).not.toBeInTheDocument();
  });

  it('still loads and stamps when the suggestions endpoint fails', async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 0, end_s: 10 }),
      ],
    });
    server.use(
      http.get('/api/episodes/:id/matches/suggestions', () =>
        HttpResponse.json({ detail: 'suggestions exploded' }, { status: 500 }),
      ),
    );
    renderReviewPage();
    await waitForCase();

    expect(await screen.findByText('Suggestions unavailable')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Stamp identity' }));
    await waitFor(() => expect(api.writes).toBe(1));
  });

  it('clears dismissals when the episode changes', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [CLEARED_MATCH],
      turns: [
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 0, end_s: 10 }),
      ],
      suggestions: makeIdentitySuggestions({
        clusters: [makeClusterSuggestion({ cluster: 'SPEAKER_01' })],
      }),
    });
    renderReviewPage(NEXT_EPISODE_ID);
    await waitForCase();

    await user.click(
      screen.getByRole('button', {
        name: 'Dismiss suggestions for SUBJECT 01',
      }),
    );
    expect(
      screen.queryByRole('group', { name: 'Suggestions' }),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Go to episode' }));

    expect(
      await screen.findByRole('group', { name: 'Suggestions' }),
    ).toBeInTheDocument();
  });
});

describe('MappingPage status badges', () => {
  const oneTurn = [makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 })];

  async function sheet(): Promise<HTMLElement> {
    return screen.findByRole('region', { name: 'SUBJECT 01 case file' });
  }

  it.each([
    ['Unreviewed', makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 })],
    [
      'Assigned (unconfirmed)',
      makeMatch({
        cluster: 'SPEAKER_00',
        person_id: PERSON_ID,
        person_name: 'Moran',
        confirmed: false,
        turn_count: 1,
        duration_s: 10,
      }),
    ],
    [
      'Assigned',
      makeMatch({
        cluster: 'SPEAKER_00',
        person_id: PERSON_ID,
        person_name: 'Moran',
        confirmed: true,
        face_track_id: null,
        voiceprint: false,
        turn_count: 1,
        duration_s: 10,
      }),
    ],
  ])('shows the %s badge in both the sheet header and the identity panel', async (label, match) => {
    serveReviewApi({ matches: [match], turns: oneTurn });
    renderReviewPage();
    await waitForCase();

    // Sheet header badge + IdentityPanel identity-state badge: the shared
    // draft-status helper keeps the two in agreement.
    expect(within(await sheet()).getAllByText(label as string)).toHaveLength(2);
  });

  it('shows Unsaved changes in both badges after a draft edit', async () => {
    const user = userEvent.setup();
    serveReviewApi({
      matches: [makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 })],
      turns: oneTurn,
    });
    renderReviewPage();
    await waitForCase();

    await selectPerson(user, 'Moran');

    expect(within(await sheet()).getAllByText('Unsaved changes')).toHaveLength(2);
  });
});

describe('MappingPage export job', () => {
  function serveExportJob(status: 'running' | 'failed', message: string) {
    serveReviewApi({
      matches: [makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 })],
    });
    server.use(
      http.get('/api/jobs', () =>
        HttpResponse.json({
          items: [
            makeJob({ kind: 'export_labels', status, progress: 0.5, message }),
          ],
          total: 1,
          limit: 100,
          offset: 0,
        }),
      ),
    );
  }

  it('labels a running export job and hides its backend message', async () => {
    serveExportJob('running', 'track without embedding');
    renderReviewPage();
    await waitForCase();

    expect(await screen.findByText('Running · 50%')).toBeInTheDocument();
    expect(screen.queryByText(/running · 50%/)).not.toBeInTheDocument();
    expect(screen.queryByText('track without embedding')).not.toBeInTheDocument();
    expect(
      screen.queryByText('Some face tracks have no face data yet.'),
    ).not.toBeInTheDocument();
  });

  it('shows the operator-mapped message for a failed export job', async () => {
    serveExportJob('failed', 'track without embedding');
    renderReviewPage();
    await waitForCase();

    expect(await screen.findByText('Failed · 50%')).toBeInTheDocument();
    expect(
      screen.getByText('Some face tracks have no face data yet.'),
    ).toBeInTheDocument();
    expect(screen.queryByText('track without embedding')).not.toBeInTheDocument();
  });
});

describe('MappingPage split', () => {
  it('splits a turn into a new subject, selects it and announces the outcome', async () => {
    const user = userEvent.setup();
    const api = serveReviewApi({
      matches: [
        makeMatch({ cluster: 'SPEAKER_00', turn_count: 2, duration_s: 20 }),
      ],
      turns: [
        makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
        makeTurn({ id: 'turn-b', cluster: 'SPEAKER_00', start_s: 20, end_s: 30 }),
        makeTurn({ id: 'turn-c', cluster: 'SPEAKER_01', start_s: 40, end_s: 50 }),
      ],
    });
    renderReviewPage();
    await waitForCase();

    await user.click(screen.getByRole('button', { name: /Split subject/ }));
    await user.click(screen.getByRole('checkbox', { name: /0:20/ }));
    await user.click(screen.getByRole('button', { name: 'Split subject' }));

    await waitFor(() =>
      expect(
        screen.getByRole('status', { name: 'Review updates' }),
      ).toHaveTextContent('Subject split into SUBJECT 02.'),
    );
    expect(api.splits).toEqual([
      { cluster: 'SPEAKER_00', turn_ids: ['turn-b'] },
    ]);
    // The reloaded case file contains the new cluster and it is selected:
    // its sheet header names the subject code (not the raw cluster) and
    // its queue row (now SUBJECT 02) is active.
    const sheet = await screen.findByRole('region', {
      name: 'SUBJECT 02 case file',
    });
    expect(within(sheet).getByText('SUBJECT 02')).toBeInTheDocument();
    expect(within(sheet).queryByText(/SPEAKER_00:s1/)).not.toBeInTheDocument();
    await waitFor(() =>
      expect(
        within(queue()).getByRole('option', { name: /SUBJECT 02/ }),
      ).toHaveAttribute('aria-selected', 'true'),
    );
  });

  it('mock split rejects turns from another cluster and taken target names', async () => {
    const api = serveReviewApi({
      matches: [
        makeMatch({ cluster: 'SPEAKER_00', turn_count: 1, duration_s: 10 }),
      ],
      turns: [
        makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
        makeTurn({ id: 'turn-c', cluster: 'SPEAKER_01', start_s: 40, end_s: 50 }),
      ],
    });

    await expect(
      dossierApi.splitCluster(EPISODE_ID, 'SPEAKER_00', ['turn-c']),
    ).rejects.toThrow(/does not belong to cluster 'SPEAKER_00'/);
    await expect(
      dossierApi.splitCluster(EPISODE_ID, 'SPEAKER_00', ['turn-a'], 'SPEAKER_01'),
    ).rejects.toThrow(/already exists in this episode/);
    await expect(
      dossierApi.splitCluster(EPISODE_ID, 'SPEAKER_00', []),
    ).rejects.toThrow(/at least one turn/);
    expect(api.splits).toEqual([]);
  });
});
