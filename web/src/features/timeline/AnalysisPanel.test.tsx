import { render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { AnalysisPanel, type AnalysisPanelProps } from './AnalysisPanel';
import { makeJob } from '../../test/fixtures';
import type { AnalysisJobKind } from '../../api/client';

const SUB_STEPS: [string, AnalysisJobKind][] = [
  ['Detect faces', 'detect_faces'],
  ['Diarize', 'diarize_episode'],
  ['Embed voices', 'embed_voices'],
  ['Active speaker', 'detect_asd'],
];

// Locate a step card by role + visible label text (no class selectors):
// starting from the label, walk up to the ancestor that owns exactly one
// Run button while its parent (the card grid) owns more than one.
function cardFor(label: string): HTMLElement {
  let node: HTMLElement | null = screen.getByText(label, { exact: true });
  while (node) {
    const runs = within(node).queryAllByRole('button', { name: 'Run' }).length;
    const parentRuns = node.parentElement
      ? within(node.parentElement).queryAllByRole('button', { name: 'Run' }).length
      : 0;
    if (runs === 1 && parentRuns > runs) return node;
    node = node.parentElement;
  }
  throw new Error(`no card found for step ${label}`);
}

function renderPanel(props: Partial<AnalysisPanelProps> = {}) {
  render(
    <AnalysisPanel jobs={[]} onEnqueue={vi.fn()} {...props} />,
  );
  return cardFor;
}

describe('AnalysisPanel step states', () => {
  it('shows No results yet for every step with no job and no outputs', () => {
    const card = renderPanel();
    for (const [label] of [['Analyze episode'], ...SUB_STEPS]) {
      expect(within(card(label)).getByText('No results yet.')).toBeInTheDocument();
    }
  });

  // One representative step per precedence block below (Detect faces); the
  // per-step repetition added no distinct behaviour.
  it('shows Ran via Analyze episode with the analyze time for a step when outputs exist and no separate job ran', () => {
    const [label, kind] = SUB_STEPS[0];
    const analyze = makeJob({
      kind: 'analyze_episode',
      status: 'succeeded',
      finished_at: '2026-01-02T03:04:05Z',
    });
    const card = renderPanel({ jobs: [analyze], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText(/Ran via Analyze/)).toBeInTheDocument();
    // A time is appended after the attribution (locale format not pinned).
    expect(step.textContent).toMatch(/·\s*\S/);
    // The analyze step itself keeps its separate-job state.
    expect(within(card('Analyze episode')).getByText('Done')).toBeInTheDocument();
    expect(
      within(card('Analyze episode')).queryByText(/Ran via Analyze/),
    ).not.toBeInTheDocument();
  });

  it('shows neutral done wording when outputs exist but no analyze job is recorded', () => {
    const card = renderPanel({ outputs: { detect_faces: true } });
    const step = card('Detect faces');
    expect(within(step).getByText(/no separate run/)).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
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
    expect(within(step).getByText(/no separate run/)).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
  });

  it('never shows Ran via Analyze episode for the analyze step itself', () => {
    const card = renderPanel({ outputs: { analyze_episode: true } });
    expect(within(card('Analyze episode')).getByText('No results yet.')).toBeInTheDocument();
  });

  it('surfaces a failed separate job for a step even when outputs exist', () => {
    const [label, kind] = SUB_STEPS[0];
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
      within(step).queryByText(/Ran via Analyze/),
    ).not.toBeInTheDocument();
  });

  it('shows a running separate job for a step ahead of outputs', () => {
    const [label, kind] = SUB_STEPS[0];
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
      within(step).queryByText(/Ran via Analyze/),
    ).not.toBeInTheDocument();
    expect(within(step).getByRole('button', { name: 'Run' })).toBeDisabled();
  });

  it('shows a succeeded separate job for a step ahead of outputs', () => {
    const [label, kind] = SUB_STEPS[0];
    const succeeded = makeJob({ kind, status: 'succeeded', progress: 1 });
    const card = renderPanel({ jobs: [succeeded], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText('Done')).toBeInTheDocument();
    expect(
      within(step).queryByText(/Ran via Analyze/),
    ).not.toBeInTheDocument();
  });
});
