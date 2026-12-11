import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { MappingPage } from '../../pages/MappingPage';
import { IdentityPanel } from './IdentityPanel';
import { MergeDialog } from './MergeDialog';
import { SplitDialog } from './SplitDialog';
import { expectNoSeriousAxeViolations } from '../../test/axe';
import { serveReviewApi, CLEARED_MATCH } from '../../test/review-api';
import {
  EPISODE_ID,
  SHOW_ID,
  makeIdentitySuggestions,
  makePerson,
  makeSubject,
  makeTurn,
} from '../../test/fixtures';

async function renderReviewShell() {
  serveReviewApi({
    matches: [CLEARED_MATCH],
    turns: [
      makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
      makeTurn({ id: 'turn-b', cluster: 'SPEAKER_01', start_s: 20, end_s: 30 }),
    ],
    suggestions: makeIdentitySuggestions(),
  });
  render(
    <MemoryRouter initialEntries={[`/episodes/${EPISODE_ID}/mapping`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id/mapping" element={<MappingPage />} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>,
  );
  await screen.findByRole('heading', { name: 'Identity review' });
  await screen.findByRole('listbox', { name: 'Subject queue' });
  await within(screen.getByRole('listbox', { name: 'Subject queue' })).findByRole(
    'option',
    { name: /SUBJECT 01/ },
  );
}

const subjects = [
  makeSubject({
    cluster: 'a',
    code: 'SUBJECT 01',
    personName: 'Moran',
    faceTrackId: '44444444-4444-4444-8444-444444444444',
  }),
  makeSubject({
    cluster: 'b',
    code: 'SUBJECT 02',
    turnCount: 2,
  }),
];

describe('axe', () => {
  it('finds no serious or critical violations on the review shell', async () => {
    await renderReviewShell();
    await expectNoSeriousAxeViolations(document.body);
  });

  it('finds none in the merge dialog', async () => {
    render(
      <MergeDialog
        open
        episodeId={EPISODE_ID}
        subjects={subjects}
        currentCluster="a"
        onOpenChange={() => {}}
        onMerged={() => {}}
      />,
    );
    const dialog = await screen.findByRole('dialog');
    await expectNoSeriousAxeViolations(dialog);
  });

  it('finds none in the split dialog', async () => {
    render(
      <SplitDialog
        open
        episodeId={EPISODE_ID}
        subject={makeSubject({
          cluster: 'SPEAKER_00',
          code: 'SUBJECT 01',
          turns: [
            makeTurn({
              id: 'turn-a',
              cluster: 'SPEAKER_00',
              start_s: 0,
              end_s: 10,
            }),
            makeTurn({
              id: 'turn-b',
              cluster: 'SPEAKER_00',
              start_s: 65,
              end_s: 75,
            }),
          ],
        })}
        onOpenChange={() => {}}
        onSplit={() => {}}
      />,
    );
    const dialog = await screen.findByRole('dialog', {
      name: 'Split subject…',
    });
    expect(
      screen.getByRole('checkbox', { name: 'Turn 1: 00:00–00:10 · 10s' }),
    ).toBeInTheDocument();
    await expectNoSeriousAxeViolations(dialog);
  });

  it('finds none in the create-person dialog', async () => {
    const user = userEvent.setup();
    render(
      <IdentityPanel
        subject={subjects[0]}
        draft={{ personId: '', faceTrackId: '' }}
        dirty={false}
        people={[makePerson()]}
        showId={SHOW_ID}
        suggestions={null}
        suggestionsUnavailable={false}
        suggestionsDismissed={false}
        onPersonChange={() => {}}
        onPeopleChange={() => {}}
        onFaceChange={() => {}}
        onDismiss={() => {}}
        onOpenMerge={() => {}}
        onOpenSplit={() => {}}
      />,
    );
    await user.click(screen.getByRole('button', { name: /Create person/ }));
    const dialog = await screen.findByRole('dialog', { name: 'Create person' });
    expect(dialog).toBeInTheDocument();
    await expectNoSeriousAxeViolations(dialog);
  });
});
