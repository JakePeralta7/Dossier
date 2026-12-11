import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ReactRouterUiProvider } from '@ui/adapters/react-router';
import { api } from '../../api/client';
import { EPISODE_ID, makeEpisode } from '../../test/fixtures';
import type { UseEditorSessionResult } from './useEditorSession';
import { EditorPage } from './EditorPage';

const sessionHook = vi.hoisted(() => vi.fn());

vi.mock('./useEditorSession', () => ({
  useEditorSession: sessionHook,
}));

function makeSession(
  overrides: Partial<UseEditorSessionResult> = {},
): UseEditorSessionResult {
  return {
    state: 'opening',
    statusText: 'Opening the editor…',
    warnings: [],
    error: null,
    dirty: false,
    missingMediaCount: 0,
    savedRevision: null,
    canReopen: false,
    reopen: vi.fn(),
    iframeKey: 0,
    iframeRef: { current: null },
    iframeSrc: '/editor/?host=parent',
    ...overrides,
  };
}

type EpisodeDetailFixture = ReturnType<typeof makeEpisode>;

function renderEditorPage({
  session = makeSession(),
  episodeId = EPISODE_ID,
  getEpisode,
}: {
  session?: UseEditorSessionResult;
  episodeId?: string;
  getEpisode?: () => Promise<EpisodeDetailFixture>;
} = {}) {
  sessionHook.mockReturnValue(session);
  const getEpisodeSpy = vi
    .spyOn(api, 'getEpisode')
    .mockImplementation(getEpisode ?? (async () => makeEpisode({ title: 'Pilot' })));

  const tree = () => (
    <MemoryRouter initialEntries={[`/episodes/${episodeId}/editor`]}>
      <ReactRouterUiProvider>
        <Routes>
          <Route path="/episodes/:id/editor" element={<EditorPage />} />
          <Route path="/episodes/:id" element={<p>Episode page</p>} />
        </Routes>
      </ReactRouterUiProvider>
    </MemoryRouter>
  );

  const result = render(tree());
  return {
    ...result,
    session,
    getEpisodeSpy,
    rerenderEditor: () => result.rerender(tree()),
  };
}

beforeEach(() => {
  sessionHook.mockReset();
  document.title = '';
});

describe('EditorPage rail', () => {
  it('shows the fallback back label while loading, then the real episode name and title', async () => {
    let resolveEpisode: (episode: EpisodeDetailFixture) => void = () => {};
    const pending = new Promise<EpisodeDetailFixture>((resolve) => {
      resolveEpisode = resolve;
    });
    renderEditorPage({ getEpisode: () => pending });

    expect(screen.getByRole('link', { name: /back to episode/i })).toBeVisible();
    expect(document.title).toBe('Editor');

    resolveEpisode(makeEpisode({ title: 'Pilot' }));

    expect(await screen.findByRole('link', { name: /back to pilot/i })).toBeVisible();
    await waitFor(() => expect(document.title).toBe('Editor — Pilot'));
    expect(screen.queryByText(EPISODE_ID)).not.toBeInTheDocument();
  });

  it('keeps the fallback label and plain title when the episode fetch fails', async () => {
    renderEditorPage({
      getEpisode: async () => {
        throw new Error('episode unavailable');
      },
    });

    expect(await screen.findByRole('link', { name: /back to episode/i })).toBeVisible();
    await waitFor(() => expect(document.title).toBe('Editor'));
    expect(screen.queryByText(EPISODE_ID)).not.toBeInTheDocument();
  });

  it('announces the opening status and offers no reopen or theme toggle', async () => {
    renderEditorPage();
    await screen.findByRole('link', { name: /back to pilot/i });

    const status = screen.getByText('Opening the editor…');
    expect(status).toHaveAttribute('aria-live', 'polite');
    expect(status).toHaveClass('text-fg-muted');
    expect(screen.queryByRole('button', { name: /reopen editor/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /theme/i })).not.toBeInTheDocument();
    expect(screen.queryByText('Unsaved changes')).not.toBeInTheDocument();
    // The rail gutter matches the Alert flush inset so strip text aligns.
    const rail = screen.getByRole('banner');
    expect(rail).toHaveClass('px-page-x');
    expect(rail).toHaveClass('bg-bg-surface');
    expect(rail).toHaveClass('border-b');
    expect(rail).toHaveClass('border-border');
  });

  it('shows the editing status without the dirty mark while clean', async () => {
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Saving creates a new Dossier revision.',
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    expect(
      screen.getByText('Editing. Saving creates a new Dossier revision.'),
    ).toBeVisible();
    expect(screen.queryByText('Unsaved changes')).not.toBeInTheDocument();
    expect(
      screen.getByRole('banner').querySelector('[aria-hidden="true"].bg-accent-500'),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /reopen editor/i })).not.toBeInTheDocument();
  });

  it('shows the accent dirty bar and Unsaved changes text beside the status while dirty', async () => {
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Unsaved changes in the editor.',
        dirty: true,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    expect(screen.getByText('Unsaved changes')).toBeVisible();
    expect(
      screen.getByRole('banner').querySelector('[aria-hidden="true"].bg-accent-500'),
    ).toBeInTheDocument();
  });

  it('offers Reopen in the saved state with a consequence-spelling label', async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: 'saved',
        statusText: 'Saved r7. Reopen to load the newest revision.',
        savedRevision: 7,
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    const button = screen.getByRole('button', {
      name: 'Reopen editor to load the newest revision',
    });
    await user.click(button);
    expect(reopen).toHaveBeenCalledTimes(1);
  });

  it('renders the stale error as a flush strip with an inline reopen action', async () => {
    const user = userEvent.setup();
    const reopen = vi.fn();
    renderEditorPage({
      session: makeSession({
        state: 'stale',
        statusText: 'Save rejected.',
        error: 'Saved elsewhere. Nothing was written. Reopen to load the newest revision.',
        canReopen: true,
        reopen,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    const alert = screen.getByRole('alert');
    expect(alert).toHaveTextContent('Saved elsewhere. Nothing was written.');
    const classes = alert.className.split(' ');
    expect(classes).toContain('w-full');
    expect(classes).toContain('border-b');
    expect(classes).toContain('px-page-x');
    expect(classes).not.toContain('rounded-md');

    await user.click(
      within(alert).getByRole('button', { name: /reopen editor to load the newest revision/i }),
    );
    expect(reopen).toHaveBeenCalledTimes(1);
    // The rail carries the same action at its right edge.
    expect(screen.getAllByRole('button', { name: /reopen editor/i })).toHaveLength(2);
  });

  it.each([
    ['expired', 'This editor session has expired. Nothing was written. Reopen to try again.'],
    ['failed', 'The editor failed: boom'],
  ] as const)('offers reopen in the %s state with its error strip', async (state, error) => {
    renderEditorPage({
      session: makeSession({
        state,
        statusText: state === 'failed' ? 'Could not open the editor.' : 'This editor session has expired.',
        error,
        canReopen: true,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    expect(screen.getByRole('alert')).toHaveTextContent(error);
    expect(screen.getAllByRole('button', { name: /reopen editor/i })).toHaveLength(2);
  });

  it('renders hook warnings as flush warning strips under the rail', async () => {
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Saving creates a new Dossier revision.',
        warnings: ['The project opened with 2 missing media file(s).'],
        missingMediaCount: 2,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    const warning = screen.getByRole('status');
    expect(warning).toHaveAttribute('data-tone', 'warning');
    expect(warning).toHaveTextContent('2 missing media file(s)');
    const classes = warning.className.split(' ');
    expect(classes).toContain('px-page-x');
    expect(classes).toContain('border-b');
    expect(classes).not.toContain('rounded-md');
  });
});

describe('EditorPage stage', () => {
  it('mounts the editor iframe with the bridge permissions and a descriptive title', async () => {
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Saving creates a new Dossier revision.',
      }),
    });

    const iframe = await screen.findByTitle('FilmCraft editor — Pilot');
    expect(iframe).toHaveAttribute('src', '/editor/?host=parent');
    expect(iframe).toHaveAttribute('allow', 'fullscreen; clipboard-read; clipboard-write');
    expect(iframe).toHaveAttribute('allowfullscreen');
    expect(iframe).toHaveClass('animate-fade-in');
    expect(iframe).toHaveClass('h-full');
    expect(iframe).toHaveClass('w-full');
  });

  it('fades in only after the current generation leaves waiting, and resets on reopen', async () => {
    const session = makeSession({
      state: 'waiting',
      statusText: 'Waiting for the editor…',
    });
    const { rerenderEditor } = renderEditorPage({ session });

    const iframe = await screen.findByTitle('FilmCraft editor — Pilot');
    // Present but not animating: the editor has not signalled ready yet.
    expect(iframe).not.toHaveClass('animate-fade-in');

    // filmcraft:ready resolves the wait; the hook moves to importing.
    session.state = 'importing';
    session.statusText = 'Loading clip 1 of 3: a.mp4…';
    rerenderEditor();
    expect(screen.getByTitle('FilmCraft editor — Pilot')).toBe(iframe);
    expect(iframe).toHaveClass('animate-fade-in');

    session.state = 'editing';
    session.statusText = 'Editing. Saving creates a new Dossier revision.';
    rerenderEditor();
    expect(iframe).toHaveClass('animate-fade-in');

    // A failure after ready keeps the latch (no class removal/replay).
    session.state = 'failed';
    session.statusText = 'The editor failed.';
    rerenderEditor();
    expect(iframe).toHaveClass('animate-fade-in');

    // Reopen: the hook bumps the generation key before its snapshot resets
    // through opening/waiting, so the new iframe must not fade in on either
    // the stale snapshot or the pre-ready states.
    session.iframeKey = 1;
    session.state = 'saved';
    rerenderEditor();
    const reopened = screen.getByTitle('FilmCraft editor — Pilot');
    expect(reopened).not.toBe(iframe);
    expect(reopened).not.toHaveClass('animate-fade-in');

    session.state = 'opening';
    session.statusText = 'Opening the editor…';
    rerenderEditor();
    expect(reopened).not.toHaveClass('animate-fade-in');

    session.state = 'waiting';
    session.statusText = 'Waiting for the editor…';
    rerenderEditor();
    expect(reopened).not.toHaveClass('animate-fade-in');

    session.state = 'importing';
    session.statusText = 'Loading clip 1 of 3: a.mp4…';
    rerenderEditor();
    expect(screen.getByTitle('FilmCraft editor — Pilot')).toBe(reopened);
    expect(reopened).toHaveClass('animate-fade-in');
  });

  it('does not fade in when the editor fails before ready', async () => {
    const session = makeSession({
      state: 'waiting',
      statusText: 'Waiting for the editor…',
    });
    const { rerenderEditor } = renderEditorPage({ session });

    const iframe = await screen.findByTitle('FilmCraft editor — Pilot');
    expect(iframe).not.toHaveClass('animate-fade-in');

    session.state = 'failed';
    session.statusText = 'Could not open the editor.';
    session.error = 'The editor did not become ready in time.';
    rerenderEditor();

    expect(screen.getByTitle('FilmCraft editor — Pilot')).toBe(iframe);
    expect(iframe).not.toHaveClass('animate-fade-in');
  });

  it('remounts the iframe when the session generation changes', async () => {
    const session = makeSession({
      state: 'editing',
      statusText: 'Editing. Saving creates a new Dossier revision.',
    });
    const { rerenderEditor } = renderEditorPage({ session });

    const first = await screen.findByTitle('FilmCraft editor — Pilot');
    session.iframeKey = 1;
    rerenderEditor();

    const second = await screen.findByTitle('FilmCraft editor — Pilot');
    expect(second).not.toBe(first);
  });
});

describe('EditorPage leaving', () => {
  it('confirms before leaving while dirty and stays put when declined', async () => {
    const user = userEvent.setup();
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Unsaved changes in the editor.',
        dirty: true,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    await user.click(screen.getByRole('link', { name: /back to pilot/i }));

    expect(confirm).toHaveBeenCalledWith(expect.stringContaining('Unsaved changes'));
    expect(screen.queryByText('Episode page')).not.toBeInTheDocument();
    expect(screen.getByText('Unsaved changes')).toBeVisible();
  });

  it('leaves while dirty after confirmation', async () => {
    const user = userEvent.setup();
    const confirm = vi.fn(() => true);
    vi.stubGlobal('confirm', confirm);
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Unsaved changes in the editor.',
        dirty: true,
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    await user.click(screen.getByRole('link', { name: /back to pilot/i }));

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(await screen.findByText('Episode page')).toBeVisible();
  });

  it('leaves without confirming while clean', async () => {
    const user = userEvent.setup();
    const confirm = vi.fn(() => true);
    vi.stubGlobal('confirm', confirm);
    renderEditorPage({
      session: makeSession({
        state: 'editing',
        statusText: 'Editing. Saving creates a new Dossier revision.',
      }),
    });
    await screen.findByRole('link', { name: /back to pilot/i });

    await user.click(screen.getByRole('link', { name: /back to pilot/i }));

    expect(confirm).not.toHaveBeenCalled();
    expect(await screen.findByText('Episode page')).toBeVisible();
  });
});

describe('EditorPage invalid episode id', () => {
  it('renders the plain-language error state without calling the API or mounting the editor', async () => {
    renderEditorPage({ episodeId: 'not-a-uuid' });

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent(
      'This link does not point to a valid episode. Open the editor from an episode in Dossier.',
    );
    expect(sessionHook).toHaveBeenCalledWith(null);
    expect(screen.queryByTitle(/FilmCraft editor/)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /reopen editor/i })).not.toBeInTheDocument();

    const back = screen.getByRole('link', { name: /back to episode/i });
    expect(back).toHaveAttribute('href', '/episodes/not-a-uuid');
    await waitFor(() => expect(document.title).toBe('Editor'));
  });

  it('never fetches the episode for a malformed id', () => {
    const { getEpisodeSpy } = renderEditorPage({ episodeId: 'not-a-uuid' });
    expect(getEpisodeSpy).not.toHaveBeenCalled();
  });
});
