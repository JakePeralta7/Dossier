import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { describe, expect, it, vi } from 'vitest';
import { EPISODE_ID, makeSubject, makeTurn } from '../../test/fixtures';
import { server } from '../../test/server';
import { SplitDialog, type SplitDialogProps } from './SplitDialog';

const subject = makeSubject({
  cluster: 'SPEAKER_00',
  code: 'SUBJECT 01',
  turns: [
    makeTurn({ id: 'turn-a', cluster: 'SPEAKER_00', start_s: 0, end_s: 10 }),
    makeTurn({ id: 'turn-b', cluster: 'SPEAKER_00', start_s: 65, end_s: 75 }),
    makeTurn({ id: 'turn-c', cluster: 'SPEAKER_00', start_s: 120, end_s: 132 }),
  ],
});

function renderDialog(overrides: Partial<SplitDialogProps> = {}) {
  const props = {
    open: true,
    episodeId: EPISODE_ID,
    subject,
    onOpenChange: vi.fn(),
    onSplit: vi.fn(),
    ...overrides,
  };
  render(<SplitDialog {...props} />);
  return props;
}

function serveSplit(
  respond: (body: { turn_ids: string[]; new_cluster?: string }) => Response,
) {
  const calls: Array<{ turn_ids: string[]; new_cluster?: string }> = [];
  server.use(
    http.post('/api/episodes/:id/matches/:cluster/split', async ({ request }) => {
      const body = (await request.json()) as {
        turn_ids: string[];
        new_cluster?: string;
      };
      calls.push(body);
      return respond(body);
    }),
  );
  return calls;
}

describe('SplitDialog', () => {
  it('lists turns with their range and duration and gates submit on selection', async () => {
    const user = userEvent.setup();
    renderDialog();

    expect(
      screen.getByRole('checkbox', { name: 'Turn 1: 00:00–00:10 · 10s' }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('checkbox', { name: 'Turn 2: 01:05–01:15 · 10s' }),
    ).toBeInTheDocument();
    expect(screen.getByText('0 selected')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: 'Split subject' }),
    ).toBeDisabled();

    const first = screen.getByRole('checkbox', { name: /00:00/ });
    await user.click(first);
    expect(screen.getByText('1 selected')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: 'Split subject' }),
    ).toBeEnabled();

    await user.click(first);
    expect(screen.getByText('0 selected')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: 'Split subject' }),
    ).toBeDisabled();
  });

  it('submits selected turn ids in turn order with no new cluster when blank', async () => {
    const user = userEvent.setup();
    const calls = serveSplit((body) =>
      HttpResponse.json({
        cluster: body.new_cluster ?? 'SPEAKER_00:s1',
        moved: body.turn_ids.length,
      }),
    );
    const props = renderDialog();

    // Click out of order: the payload still follows the turn listing.
    await user.click(screen.getByRole('checkbox', { name: /01:05/ }));
    await user.click(screen.getByRole('checkbox', { name: /00:00/ }));
    await user.click(screen.getByRole('button', { name: 'Split subject' }));

    await waitFor(() => expect(props.onSplit).toHaveBeenCalledWith('SPEAKER_00:s1'));
    expect(calls).toEqual([{ turn_ids: ['turn-a', 'turn-b'] }]);
    expect(props.onOpenChange).toHaveBeenCalledWith(false);
  });

  it('sends a trimmed explicit new cluster name', async () => {
    const user = userEvent.setup();
    const calls = serveSplit((body) =>
      HttpResponse.json({
        cluster: body.new_cluster ?? 'SPEAKER_00:s1',
        moved: body.turn_ids.length,
      }),
    );
    const props = renderDialog();

    await user.click(screen.getByRole('checkbox', { name: /02:00/ }));
    await user.type(
      screen.getByLabelText(/New subject name/),
      '  SPEAKER_00:guest  ',
    );
    await user.click(screen.getByRole('button', { name: 'Split subject' }));

    await waitFor(() =>
      expect(props.onSplit).toHaveBeenCalledWith('SPEAKER_00:guest'),
    );
    expect(calls).toEqual([
      { turn_ids: ['turn-c'], new_cluster: 'SPEAKER_00:guest' },
    ]);
  });

  it('shows the server error inline and stays open', async () => {
    const user = userEvent.setup();
    serveSplit(() =>
      HttpResponse.json(
        {
          code: 'Unprocessable Entity',
          detail: "cluster 'SPEAKER_00:guest' already exists in this episode",
        },
        { status: 422 },
      ),
    );
    const props = renderDialog();

    await user.click(screen.getByRole('checkbox', { name: /00:00/ }));
    await user.click(screen.getByRole('button', { name: 'Split subject' }));

    expect(
      await screen.findByText(/already exists in this episode/),
    ).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent(/already exists/);
    expect(props.onSplit).not.toHaveBeenCalled();
    expect(props.onOpenChange).not.toHaveBeenCalledWith(false);
  });

  it('reveals the first 100 rows and notes the total', () => {
    const many = makeSubject({
      cluster: 'SPEAKER_00',
      code: 'SUBJECT 01',
      turns: Array.from({ length: 105 }, (_, index) =>
        makeTurn({
          id: `turn-${index}`,
          cluster: 'SPEAKER_00',
          start_s: index * 20,
          end_s: index * 20 + 10,
        }),
      ),
    });
    renderDialog({ subject: many });

    expect(screen.getAllByRole('checkbox')).toHaveLength(100);
    expect(screen.getByText('Showing 100 of 105 turns.')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: 'Show more turns' }),
    ).toBeInTheDocument();
  });

  it('selects turn 101 via Show more turns and submits it with earlier picks', async () => {
    const user = userEvent.setup();
    const calls = serveSplit((body) =>
      HttpResponse.json({
        cluster: body.new_cluster ?? 'SPEAKER_00:s1',
        moved: body.turn_ids.length,
      }),
    );
    const many = makeSubject({
      cluster: 'SPEAKER_00',
      code: 'SUBJECT 01',
      turns: Array.from({ length: 105 }, (_, index) =>
        makeTurn({
          id: `turn-${index}`,
          cluster: 'SPEAKER_00',
          start_s: index * 20,
          end_s: index * 20 + 10,
        }),
      ),
    });
    const props = renderDialog({ subject: many });

    // Turn 101 (index 100) is past the first window and unreachable until revealed.
    expect(
      screen.queryByRole('checkbox', { name: /Turn 101:/ }),
    ).not.toBeInTheDocument();

    // An early pick must survive the reveal step.
    await user.click(
      screen.getByRole('checkbox', { name: 'Turn 1: 00:00–00:10 · 10s' }),
    );
    await user.click(screen.getByRole('button', { name: 'Show more turns' }));

    expect(screen.getAllByRole('checkbox')).toHaveLength(105);
    expect(screen.getByText('Showing 105 of 105 turns.')).toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Show more turns' }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole('checkbox', { name: 'Turn 1: 00:00–00:10 · 10s' }),
    ).toBeChecked();

    await user.click(
      screen.getByRole('checkbox', { name: 'Turn 101: 33:20–33:30 · 10s' }),
    );
    expect(screen.getByText('2 selected')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Split subject' }));

    await waitFor(() =>
      expect(props.onSplit).toHaveBeenCalledWith('SPEAKER_00:s1'),
    );
    expect(calls).toEqual([{ turn_ids: ['turn-0', 'turn-100'] }]);
  });
});
