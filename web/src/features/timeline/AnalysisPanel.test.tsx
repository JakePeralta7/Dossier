import { render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { AnalysisPanel, type AnalysisPanelProps } from './AnalysisPanel';
import { makeJob } from '../../test/fixtures';
import type { AnalysisJobKind } from '../../api/client';

// Card order follows KINDS in AnalysisPanel, as do the Run buttons.
const STEP_INDEX: Record<string, number> = {
  'Analyze episode': 0,
  'Detect faces': 1,
  Diarize: 2,
  'Embed voices': 3,
  'Active speaker': 4,
};

const SUB_STEPS: [string, AnalysisJobKind][] = [
  ['Detect faces', 'detect_faces'],
  ['Diarize', 'diarize_episode'],
  ['Embed voices', 'embed_voices'],
  ['Active speaker', 'detect_asd'],
];

function renderPanel(props: Partial<AnalysisPanelProps> = {}) {
  render(
    <AnalysisPanel jobs={[]} onEnqueue={vi.fn()} {...props} />,
  );
  const cards = screen
    .getAllByRole('button', { name: 'Run' })
    .map((button) => button.closest('div.rounded-lg') as HTMLElement);
  return (label: string) => cards[STEP_INDEX[label]];
}

describe('AnalysisPanel step states', () => {
  it('shows No results yet for every step with no job and no outputs', () => {
    const card = renderPanel();
    for (const [label] of [['Analyze episode'], ...SUB_STEPS]) {
      expect(within(card(label)).getByText('No results yet.')).toBeInTheDocument();
    }
  });

  it.each(SUB_STEPS)(
    'shows Ran via Analyze episode with the analyze time for %s when outputs exist and no separate job ran',
    (label, kind) => {
      const analyze = makeJob({
        kind: 'analyze_episode',
        status: 'succeeded',
        finished_at: '2026-01-02T03:04:05Z',
      });
      const card = renderPanel({ jobs: [analyze], outputs: { [kind]: true } });
      const step = card(label);
      expect(within(step).getByText('Ran via Analyze episode')).toBeInTheDocument();
      expect(
        within(step).getByText(`· ${new Date('2026-01-02T03:04:05Z').toLocaleString()}`),
      ).toBeInTheDocument();
      // The analyze step itself keeps its separate-job state.
      expect(within(card('Analyze episode')).getByText('Done')).toBeInTheDocument();
      expect(
        within(card('Analyze episode')).queryByText('Ran via Analyze episode'),
      ).not.toBeInTheDocument();
    },
  );

  it('shows neutral done wording when outputs exist but no analyze job is recorded', () => {
    const card = renderPanel({ outputs: { detect_faces: true } });
    const step = card('Detect faces');
    expect(within(step).getByText('Done — no separate run recorded')).toBeInTheDocument();
    expect(within(step).queryByText('Ran via Analyze episode')).not.toBeInTheDocument();
    expect(within(step).queryByText(/·/)).not.toBeInTheDocument();
    // Steps without outputs stay No results yet.
    expect(within(card('Diarize')).getByText('No results yet.')).toBeInTheDocument();
    expect(within(card('Embed voices')).getByText('No results yet.')).toBeInTheDocument();
    expect(within(card('Active speaker')).getByText('No results yet.')).toBeInTheDocument();
  });

  it('shows neutral done wording when the only analyze job did not succeed', () => {
    const failedAnalyze = makeJob({
      kind: 'analyze_episode',
      status: 'failed',
      progress: 0.2,
    });
    const card = renderPanel({ jobs: [failedAnalyze], outputs: { diarize_episode: true } });
    const step = card('Diarize');
    expect(within(step).getByText('Done — no separate run recorded')).toBeInTheDocument();
    expect(within(step).queryByText('Ran via Analyze episode')).not.toBeInTheDocument();
  });

  it('never shows Ran via Analyze episode for the analyze step itself', () => {
    const card = renderPanel({ outputs: { analyze_episode: true } });
    expect(within(card('Analyze episode')).getByText('No results yet.')).toBeInTheDocument();
  });

  it.each(SUB_STEPS)(
    'surfaces a failed separate job for %s even when outputs exist',
    (label, kind) => {
      const failed = makeJob({
        kind,
        status: 'failed',
        progress: 0.4,
        message: 'boom: detector exploded',
        finished_at: '2026-01-02T03:04:05Z',
      });
      const card = renderPanel({ jobs: [failed], outputs: { [kind]: true } });
      const step = card(label);
      expect(within(step).getByText('Failed')).toBeInTheDocument();
      expect(within(step).getByText(/boom: detector exploded/)).toBeInTheDocument();
      expect(
        within(step).queryByText('Ran via Analyze episode'),
      ).not.toBeInTheDocument();
    },
  );

  it.each(SUB_STEPS)(
    'shows a running separate job for %s ahead of outputs',
    (label, kind) => {
      const running = makeJob({
        kind,
        status: 'running',
        progress: 0.25,
        message: 'vad on host',
      });
      const card = renderPanel({ jobs: [running], outputs: { [kind]: true } });
      const step = card(label);
      expect(within(step).getByText('Running')).toBeInTheDocument();
      // Progress messages are only shown for failed jobs.
      expect(within(step).queryByText(/vad on host/)).not.toBeInTheDocument();
      expect(within(step).getByText('25%')).toBeInTheDocument();
      expect(
        within(step).queryByText('Ran via Analyze episode'),
      ).not.toBeInTheDocument();
      expect(screen.getAllByRole('button', { name: 'Run' })[STEP_INDEX[label]]).toBeDisabled();
    },
  );

  it.each(SUB_STEPS)(
    'shows a succeeded separate job for %s ahead of outputs',
    (label, kind) => {
      const succeeded = makeJob({ kind, status: 'succeeded', progress: 1 });
      const card = renderPanel({ jobs: [succeeded], outputs: { [kind]: true } });
      const step = card(label);
      expect(within(step).getByText('Done')).toBeInTheDocument();
      expect(
        within(step).queryByText('Ran via Analyze episode'),
      ).not.toBeInTheDocument();
    },
  );
});
