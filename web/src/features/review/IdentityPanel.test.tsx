import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import {
  makeClusterSuggestion,
  makeFaceSuggestion,
  makeIdentityCandidate,
  makeIdentitySuggestions,
  makePerson,
  makeSubject,
  FACE_ID,
  PERSON_ID,
  SHOW_ID,
} from '../../test/fixtures';
import { IdentityPanel, type IdentityPanelProps } from './IdentityPanel';

function renderPanel(overrides: Partial<IdentityPanelProps> = {}) {
  const props: IdentityPanelProps = {
    subject: makeSubject({ cluster: 'SPEAKER_00', code: 'SUBJECT 01' }),
    draft: { personId: '', faceTrackId: '' },
    dirty: false,
    people: [makePerson()],
    showId: SHOW_ID,
    suggestions: makeIdentitySuggestions(),
    suggestionsUnavailable: false,
    suggestionsDismissed: false,
    onPersonChange: vi.fn(),
    onPeopleChange: vi.fn(),
    onFaceChange: vi.fn(),
    onDismiss: vi.fn(),
    onOpenMerge: vi.fn(),
    onOpenSplit: vi.fn(),
    ...overrides,
  };
  render(<IdentityPanel {...props} />);
  return props;
}

function suggestionGroup(): HTMLElement {
  return screen.getByRole('group', { name: 'Suggestions' });
}

describe('IdentityPanel suggestions', () => {
  it('shows the thresholds once in the header and the advisory note', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        threshold_source: `model 'voice-base' version '1' (metrics["thresholds"])`,
        match_floor: 0.6532,
        match_margin: 0.1049,
      }),
    });

    const group = suggestionGroup();
    expect(
      within(group).getByText(/Voice thresholds from a calibrated model/),
    ).toBeInTheDocument();
    expect(within(group).queryByText(/model metrics/)).not.toBeInTheDocument();
    expect(within(group).queryByText(/voice-base|metrics\["thresholds"\]/)).not.toBeInTheDocument();
    expect(within(group).getByText(/floor 0\.653/)).toBeInTheDocument();
    // The margin is a cluster-level top-1/top-2 gap: exactly one display.
    expect(within(group).getAllByText(/0\.105/)).toHaveLength(1);
    expect(
      within(group).getByText('Advisory: never satisfies clearance.'),
    ).toBeInTheDocument();
  });

  it('shows the face thresholds line when the subject has face suggestions', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        threshold_source:
          'settings (no calibrated voice model thresholds on record)',
        match_floor: 0.65,
        match_margin: 0.06,
        face_threshold_source: `model 'face-base' version '2' (metrics["thresholds"])`,
        face_match_floor: 0.7123,
        face_match_margin: 0.0876,
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [makeIdentityCandidate()],
            face_suggestions: [makeFaceSuggestion()],
          }),
        ],
      }),
    });

    const group = suggestionGroup();
    expect(
      within(group).getByText(/Voice thresholds from settings/),
    ).toBeInTheDocument();
    expect(
      within(group).getByText(/Face thresholds from a calibrated model/),
    ).toBeInTheDocument();
    expect(within(group).queryByText(/face model metrics/)).not.toBeInTheDocument();
    expect(within(group).queryByText(/no calibrated/)).not.toBeInTheDocument();
    expect(within(group).getByText(/floor 0\.712/)).toBeInTheDocument();
    expect(within(group).getAllByText(/0\.088/)).toHaveLength(1);
  });

  it('omits the face thresholds line without face suggestions for the subject', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        face_threshold_source: 'face model metrics',
        face_match_floor: 0.7123,
        face_match_margin: 0.0876,
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [makeIdentityCandidate()],
            face_suggestions: [],
          }),
        ],
      }),
    });

    const group = suggestionGroup();
    expect(
      within(group).getByText(/Voice thresholds from settings/),
    ).toBeInTheDocument();
    expect(
      within(group).queryByText(/Face thresholds/),
    ).not.toBeInTheDocument();
    expect(within(group).queryByText(/0\.712/)).not.toBeInTheDocument();
  });

  it('shows no threshold lines when suggestions are unavailable', () => {
    renderPanel({ suggestions: null, suggestionsUnavailable: true });

    const group = suggestionGroup();
    expect(within(group).getByText('Suggestions unavailable')).toBeInTheDocument();
    expect(within(group).queryByText(/Voice thresholds/)).not.toBeInTheDocument();
    expect(within(group).queryByText(/Face thresholds/)).not.toBeInTheDocument();
  });

  it('renders voice candidates in the supplied order without re-sorting', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [
              makeIdentityCandidate({ person_name: 'Zed', score: 0.4 }),
              makeIdentityCandidate({ person_name: 'Dana', score: 0.9 }),
            ],
            face_suggestions: [],
          }),
        ],
      }),
    });

    const rows = within(suggestionGroup()).getAllByRole('listitem');
    expect(rows[0]).toHaveTextContent('Zed');
    expect(rows[1]).toHaveTextContent('Dana');
  });

  it('shows Threshold met only for an accepted candidate', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [
              makeIdentityCandidate({
                person_name: 'Dana',
                accepted: true,
              }),
              makeIdentityCandidate({
                person_name: 'Moran',
                accepted: false,
              }),
            ],
            face_suggestions: [],
          }),
        ],
      }),
    });

    const rows = within(suggestionGroup()).getAllByRole('listitem');
    expect(within(rows[0]).getByText('Threshold met')).toBeInTheDocument();
    expect(within(rows[1]).queryByText('Threshold met')).toBeNull();
  });

  it('Use fills the person draft and never touches the face draft', async () => {
    const user = userEvent.setup();
    const props = renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [
              makeIdentityCandidate({ person_id: PERSON_ID, person_name: 'Dana' }),
            ],
            face_suggestions: [],
          }),
        ],
      }),
    });

    await user.click(screen.getByRole('button', { name: /Use Dana/ }));

    expect(props.onPersonChange).toHaveBeenCalledWith(PERSON_ID);
    expect(props.onFaceChange).not.toHaveBeenCalled();
  });

  it('Use face fills the face track draft and never touches the person draft', async () => {
    const user = userEvent.setup();
    const props = renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [],
            face_suggestions: [
              makeFaceSuggestion({
                face_track_id: FACE_ID,
                start_s: 65,
                end_s: 72,
                quality: 0.82,
                candidates: [
                  makeIdentityCandidate({
                    person_name: 'Dana',
                    score: 0.77,
                    accepted: true,
                    evidence: 'face',
                  }),
                ],
              }),
            ],
          }),
        ],
      }),
    });

    const group = suggestionGroup();
    expect(within(group).getByText('1:05–1:12')).toBeInTheDocument();
    expect(within(group).getByText(/quality 0\.820/)).toBeInTheDocument();
    expect(within(group).getByText(/Dana 0\.770/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Use face/ }));

    expect(props.onFaceChange).toHaveBeenCalledWith(FACE_ID);
    expect(props.onPersonChange).not.toHaveBeenCalled();
  });

  it('marks the already-selected person and disables its Use', () => {
    renderPanel({
      draft: { personId: PERSON_ID, faceTrackId: '' },
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [
              makeIdentityCandidate({ person_id: PERSON_ID, person_name: 'Dana' }),
            ],
            face_suggestions: [],
          }),
        ],
      }),
    });

    expect(screen.getByText('Selected')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Use Dana/ })).toBeDisabled();
  });

  it('dismisses the whole block through onDismiss', async () => {
    const user = userEvent.setup();
    const props = renderPanel();

    await user.click(
      screen.getByRole('button', {
        name: 'Dismiss suggestions for SUBJECT 01',
      }),
    );

    expect(props.onDismiss).toHaveBeenCalledTimes(1);
  });

  it('renders nothing for a dismissed subject', () => {
    renderPanel({ suggestionsDismissed: true });
    expect(
      screen.queryByRole('group', { name: 'Suggestions' }),
    ).not.toBeInTheDocument();
  });

  it('shows No suggestions with the most relevant skip reason', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [],
        skipped: [
          'missing voiceprints.json',
          "cluster 'SPEAKER_00': stale cluster",
        ],
      }),
    });

    const group = suggestionGroup();
    expect(within(group).getByText(/No suggestions/)).toBeInTheDocument();
    expect(
      within(group).getByText(/No speaker turns are available for this speaker yet/),
    ).toBeInTheDocument();
    expect(within(group).queryByText(/stale cluster/)).not.toBeInTheDocument();
    expect(
      within(group).queryByText(/missing voiceprints/),
    ).not.toBeInTheDocument();
  });

  it('falls back to the first skip reason when none names the cluster', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [],
        skipped: ['missing voiceprints.json'],
      }),
    });
    expect(
      within(suggestionGroup()).getByText(/Voice analysis has not run yet/),
    ).toBeInTheDocument();
    expect(
      within(suggestionGroup()).queryByText(/missing voiceprints\.json/),
    ).not.toBeInTheDocument();
  });

  it('caps voice rows at three and counts the rest', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: ['A', 'B', 'C', 'D'].map((name) =>
              makeIdentityCandidate({ person_id: name, person_name: name }),
            ),
            face_suggestions: [],
          }),
        ],
      }),
    });

    const group = suggestionGroup();
    expect(within(group).getAllByRole('listitem')).toHaveLength(3);
    expect(within(group).getByText('1 more candidates')).toBeInTheDocument();
  });

  it('caps face tracks at five', () => {
    renderPanel({
      suggestions: makeIdentitySuggestions({
        clusters: [
          makeClusterSuggestion({
            voice_candidates: [],
            face_suggestions: Array.from({ length: 6 }, (_, index) =>
              makeFaceSuggestion({
                face_track_id: `track-${index}`,
                start_s: index * 10,
                end_s: index * 10 + 5,
              }),
            ),
          }),
        ],
      }),
    });

    expect(
      within(suggestionGroup()).getAllByRole('button', { name: /Use face/ }),
    ).toHaveLength(5);
  });

  it('reports an unavailable suggestions read without an error state', () => {
    renderPanel({ suggestions: null, suggestionsUnavailable: true });

    const group = suggestionGroup();
    expect(within(group).getByText('Suggestions unavailable')).toBeInTheDocument();
    expect(within(group).queryByText(/No suggestions/)).not.toBeInTheDocument();
  });
});

describe('IdentityPanel identity state badge', () => {
  it('shows Unreviewed when no person is drafted', () => {
    renderPanel({ suggestionsDismissed: true });
    expect(screen.getByText('Unreviewed')).toBeInTheDocument();
  });

  it('shows Assigned (unconfirmed) for a draft person on an unconfirmed subject', () => {
    renderPanel({
      suggestionsDismissed: true,
      draft: { personId: PERSON_ID, faceTrackId: '' },
      subject: makeSubject({ personId: null, confirmed: false }),
    });
    expect(screen.getByText('Assigned (unconfirmed)')).toBeInTheDocument();
  });

  it('shows Assigned for the filed person on a confirmed but uncleared subject', () => {
    renderPanel({
      suggestionsDismissed: true,
      draft: { personId: PERSON_ID, faceTrackId: '' },
      subject: makeSubject({
        personId: PERSON_ID,
        confirmed: true,
        faceTrackId: null,
        voiceprint: false,
      }),
    });
    expect(screen.getByText('Assigned')).toBeInTheDocument();
  });

  it('shows Unsaved changes whenever the draft is dirty', () => {
    renderPanel({
      suggestionsDismissed: true,
      dirty: true,
      draft: { personId: PERSON_ID, faceTrackId: '' },
    });
    expect(screen.getByText('Unsaved changes')).toBeInTheDocument();
  });

  it('trims the draft person id before judging the state', () => {
    renderPanel({
      suggestionsDismissed: true,
      draft: { personId: '   ', faceTrackId: '' },
    });
    expect(screen.getByText('Unreviewed')).toBeInTheDocument();
    expect(screen.queryByText('Assigned (unconfirmed)')).not.toBeInTheDocument();
  });

  it('trims the draft person id when matching the filed person', () => {
    renderPanel({
      suggestionsDismissed: true,
      draft: { personId: `  ${PERSON_ID}  `, faceTrackId: '' },
      subject: makeSubject({
        personId: PERSON_ID,
        confirmed: true,
        faceTrackId: null,
        voiceprint: false,
      }),
    });
    expect(screen.getByText('Assigned')).toBeInTheDocument();
  });
});

describe('IdentityPanel cluster actions', () => {
  it('offers Merge with… and Split subject… beside each other', async () => {
    const user = userEvent.setup();
    const props = renderPanel();

    await user.click(screen.getByRole('button', { name: /Merge with/ }));
    expect(props.onOpenMerge).toHaveBeenCalledTimes(1);
    expect(props.onOpenSplit).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: /Split subject/ }));
    expect(props.onOpenSplit).toHaveBeenCalledTimes(1);
  });
});
