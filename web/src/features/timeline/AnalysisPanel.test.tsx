import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { AnalysisJobKind } from "../../api/client";
import { makeJob } from "../../test/fixtures";
import { renderWithQuery as render } from "../../test/query";
import { AnalysisPanel, type AnalysisPanelProps } from "./AnalysisPanel";

const SUB_STEPS: [string, AnalysisJobKind][] = [
  ["Detect faces", "detect_faces"],
  ["Diarize", "diarize_episode"],
  ["Embed voices", "embed_voices"],
  ["Transcribe", "transcribe"],
  ["Active speaker", "detect_asd"],
];

// Locate a step card by role + visible label text (no class selectors):
// starting from the label, walk up to the ancestor that owns exactly one
// Run button while its parent (the card grid) owns more than one.
function cardFor(label: string): HTMLElement {
  let node: HTMLElement | null = screen.getByText(label, { exact: true });
  while (node) {
    const runs = within(node).queryAllByRole("button", { name: "Run" }).length;
    const parentRuns = node.parentElement
      ? within(node.parentElement).queryAllByRole("button", { name: "Run" }).length
      : 0;
    if (runs === 1 && parentRuns > runs) return node;
    node = node.parentElement;
  }
  throw new Error(`no card found for step ${label}`);
}

// The analyze card may offer Resume instead of Run (failed chain root), so
// its locator accepts either button name.
function analyzeCard(): HTMLElement {
  let node: HTMLElement | null = screen.getByText("Analyze episode", { exact: true });
  while (node) {
    const runs = within(node).queryAllByRole("button", { name: /^(Run|Resume)$/ }).length;
    const parentRuns = node.parentElement
      ? within(node.parentElement).queryAllByRole("button", { name: /^(Run|Resume)$/ }).length
      : 0;
    if (runs === 1 && parentRuns > runs) return node;
    node = node.parentElement;
  }
  throw new Error("no analyze card found");
}

function renderPanel(props: Partial<AnalysisPanelProps> = {}) {
  render(<AnalysisPanel jobs={[]} onEnqueue={vi.fn()} {...props} />);
  return cardFor;
}

describe("AnalysisPanel step states", () => {
  it("shows No results yet for every step with no job and no outputs", () => {
    const card = renderPanel();
    for (const [label] of [["Analyze episode"], ...SUB_STEPS]) {
      expect(within(card(label)).getByText("No results yet.")).toBeInTheDocument();
    }
  });

  // One representative step per precedence block below (Detect faces); the
  // per-step repetition added no distinct behaviour.
  it("shows Ran via Analyze episode with the analyze time for a step when outputs exist and no separate job ran", () => {
    const [label, kind] = SUB_STEPS[0];
    const analyze = makeJob({
      kind: "analyze_episode",
      status: "succeeded",
      finished_at: "2026-01-02T03:04:05Z",
    });
    const card = renderPanel({ jobs: [analyze], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText(/Ran via Analyze/)).toBeInTheDocument();
    // A time is appended after the attribution (locale format not pinned).
    expect(step.textContent).toMatch(/·\s*\S/);
    // The analyze step itself keeps its separate-job state.
    expect(within(card("Analyze episode")).getByText("Done")).toBeInTheDocument();
    expect(within(card("Analyze episode")).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
  });

  it("shows neutral done wording when outputs exist but no analyze job is recorded", () => {
    const card = renderPanel({ outputs: { detect_faces: true } });
    const step = card("Detect faces");
    expect(within(step).getByText(/no separate run/)).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
    expect(within(step).queryByText(/·/)).not.toBeInTheDocument();
    // Steps without outputs stay No results yet.
    expect(within(card("Diarize")).getByText("No results yet.")).toBeInTheDocument();
    expect(within(card("Embed voices")).getByText("No results yet.")).toBeInTheDocument();
    expect(within(card("Active speaker")).getByText("No results yet.")).toBeInTheDocument();
  });

  it("shows neutral done wording when the only analyze job did not succeed", () => {
    const failedAnalyze = makeJob({
      kind: "analyze_episode",
      status: "failed",
      progress: 0.2,
    });
    const card = renderPanel({ jobs: [failedAnalyze], outputs: { diarize_episode: true } });
    const step = card("Diarize");
    expect(within(step).getByText(/no separate run/)).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
  });

  it("never shows Ran via Analyze episode for the analyze step itself", () => {
    const card = renderPanel({ outputs: { analyze_episode: true } });
    expect(within(card("Analyze episode")).getByText("No results yet.")).toBeInTheDocument();
  });

  it("surfaces a failed separate job for a step even when outputs exist", () => {
    const [label, kind] = SUB_STEPS[0];
    const failed = makeJob({
      kind,
      status: "failed",
      progress: 0.4,
      message: "boom: detector exploded",
      finished_at: "2026-01-02T03:04:05Z",
    });
    const card = renderPanel({ jobs: [failed], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText("Failed")).toBeInTheDocument();
    expect(within(step).getByText(/boom: detector exploded/)).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
  });

  it("shows a running separate job for a step ahead of outputs", () => {
    const [label, kind] = SUB_STEPS[0];
    const running = makeJob({
      kind,
      status: "running",
      progress: 0.25,
      message: "vad on host",
    });
    const card = renderPanel({ jobs: [running], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText("Running")).toBeInTheDocument();
    // Progress messages are only shown for failed jobs.
    expect(within(step).queryByText(/vad on host/)).not.toBeInTheDocument();
    expect(within(step).getByText("25%")).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
    expect(within(step).getByRole("button", { name: "Run" })).toBeDisabled();
  });

  it("shows a succeeded separate job for a step ahead of outputs", () => {
    const [label, kind] = SUB_STEPS[0];
    const succeeded = makeJob({ kind, status: "succeeded", progress: 1 });
    const card = renderPanel({ jobs: [succeeded], outputs: { [kind]: true } });
    const step = card(label);
    expect(within(step).getByText("Done")).toBeInTheDocument();
    expect(within(step).queryByText(/Ran via Analyze/)).not.toBeInTheDocument();
  });
});

const CHAIN_STAGES = [
  "detect_faces",
  "embed_faces",
  "diarize_episode",
  "embed_voices",
  "detect_asd_program",
  "detect_asd_others",
];

function chainJobs(rootStatus: "failed" | "succeeded") {
  const root = makeJob({
    id: "root-1",
    kind: "analyze_episode",
    status: rootStatus,
    progress: 0.62,
    message:
      rootStatus === "failed"
        ? "stage 3/6 diarize_episode failed: boom; resume by re-POSTing analyze_episode"
        : "",
    params: { include_asd: true, chain_stages: CHAIN_STAGES },
  });
  const stage = (kind: string, status: "succeeded" | "failed" | "running") =>
    makeJob({
      id: "root-1-" + kind,
      kind,
      status,
      progress: status === "succeeded" ? 1 : 0.4,
      episode_id: root.episode_id,
      params: { chain_job_id: "root-1" },
    });
  return {
    root,
    jobs: [
      root,
      stage("diarize_episode", rootStatus === "failed" ? "failed" : "succeeded"),
      stage("embed_faces", "succeeded"),
      stage("detect_faces", "succeeded"),
    ],
  };
}

describe("AnalysisPanel analysis chain", () => {
  it("offers Resume (not Run) for a failed chain root and lists stage rows as detail", async () => {
    const user = userEvent.setup();
    const onEnqueue = vi.fn(async () => undefined);
    const { jobs } = chainJobs("failed");
    renderPanel({ jobs, onEnqueue });
    const card = analyzeCard();

    const resume = within(card).getByRole("button", { name: "Resume" });
    expect(within(card).queryByRole("button", { name: "Run" })).not.toBeInTheDocument();

    // Stage detail: stored order, row status where a row exists, Pending
    // for stages whose rows are not created yet.
    const detail = within(card).getByRole("list", { name: "Analysis stages" });
    expect(within(detail).getByText("Detect faces")).toBeInTheDocument();
    expect(within(detail).getByText("Diarize episode")).toBeInTheDocument();
    expect(within(detail).getByText("Failed")).toBeInTheDocument();
    expect(within(detail).getByText("Detect active speaker (program)")).toBeInTheDocument();
    expect(within(detail).getAllByText("Pending")).toHaveLength(3);

    await user.click(resume);
    expect(onEnqueue).toHaveBeenCalledWith("analyze_episode");
  });

  it("offers Run for a succeeded chain root (rerun starts a new chain)", () => {
    const { jobs } = chainJobs("succeeded");
    renderPanel({ jobs });
    const card = analyzeCard();
    expect(within(card).getByRole("button", { name: "Run" })).toBeInTheDocument();
    expect(within(card).queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
    expect(within(card).getByRole("list", { name: "Analysis stages" })).toBeInTheDocument();
  });

  it("never treats a legacy failed analyze row as a resumable chain", () => {
    renderPanel({
      jobs: [
        makeJob({
          kind: "analyze_episode",
          status: "failed",
          progress: 0.2,
          message: "boom",
          params: {},
        }),
      ],
    });
    const card = analyzeCard();
    expect(within(card).getByRole("button", { name: "Run" })).toBeInTheDocument();
    expect(within(card).queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
    expect(within(card).queryByRole("list", { name: "Analysis stages" })).not.toBeInTheDocument();
  });
});

describe("AnalysisPanel job legibility", () => {
  it("shows the started-to-finished duration beside the status pill", () => {
    const [label, kind] = SUB_STEPS[0];
    const card = renderPanel({
      jobs: [
        makeJob({
          kind,
          status: "succeeded",
          progress: 1,
          started_at: "2026-01-01T00:01:00Z",
          finished_at: "2026-01-01T00:02:00Z",
        }),
      ],
    });
    const step = card(label);
    expect(within(step).getByText("Done")).toBeInTheDocument();
    expect(within(step).getByText(/Took 1:00/)).toBeInTheDocument();
  });

  it("shows a subtle Updating indicator only while updating", () => {
    renderPanel({ updating: true });
    expect(screen.getByText(/Updating/)).toBeInTheDocument();
  });
});
