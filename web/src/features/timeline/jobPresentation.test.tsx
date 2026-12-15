import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { makeJob } from "../../test/fixtures";
import {
  derivePipelineStages,
  formatJobDuration,
  formatRelativeTime,
  JobProgress,
  JobStatusPill,
  jobKindDisplayLabel,
  PipelineStages,
  UpdatingIndicator,
} from "./jobPresentation";

const NOW = Date.parse("2026-01-01T00:10:00Z");

describe("derivePipelineStages", () => {
  it("derives no stages when no jobs are recorded (never fakes a stage)", () => {
    expect(derivePipelineStages([])).toEqual([]);
  });

  it("orders present kinds canonically, latest row per kind wins", () => {
    const stages = derivePipelineStages([
      makeJob({ id: "embed-new", kind: "embed_voices", status: "queued" }),
      makeJob({ id: "transcribe-1", kind: "transcribe", status: "running" }),
      makeJob({ id: "diarize-1", kind: "diarize_episode", status: "failed" }),
      makeJob({ id: "embed-old", kind: "embed_voices", status: "succeeded" }),
    ]);
    expect(stages.map((stage) => stage.kind)).toEqual([
      "transcribe",
      "diarize_episode",
      "embed_voices",
    ]);
    expect(stages.map((stage) => stage.status)).toEqual(["running", "failed", "queued"]);
    expect(stages[2].job?.id).toBe("embed-new");
  });

  it("shows only kinds actually present, unknown kinds last and humanized", () => {
    const stages = derivePipelineStages([
      makeJob({ id: "mystery", kind: "mystery_kind", status: "running" }),
      makeJob({ id: "faces", kind: "detect_faces", status: "succeeded" }),
    ]);
    expect(stages.map((stage) => stage.kind)).toEqual(["detect_faces", "mystery_kind"]);
    expect(stages.map((stage) => stage.label)).toEqual(["Detect faces", "Mystery kind"]);
  });

  it("uses the API-declared chain order with pending for rows not yet created", () => {
    const root = makeJob({
      id: "root-1",
      kind: "analyze_episode",
      status: "running",
      params: { chain_stages: ["embed_voices", "detect_faces", "mystery_kind"] },
    });
    const stages = derivePipelineStages([
      root,
      makeJob({
        id: "root-1-detect_faces",
        kind: "detect_faces",
        status: "succeeded",
        params: { chain_job_id: "root-1" },
      }),
    ]);
    expect(stages.map((stage) => [stage.kind, stage.status])).toEqual([
      ["embed_voices", "pending"],
      ["detect_faces", "succeeded"],
      ["mystery_kind", "pending"],
    ]);
    expect(stages[2].label).toBe("Mystery kind");
    expect(stages[0].job).toBeNull();
  });

  it("excludes standalone jobs outside the latest chain in chain mode", () => {
    const root = makeJob({
      id: "root-1",
      kind: "analyze_episode",
      status: "running",
      params: { chain_stages: ["detect_faces", "embed_voices"] },
    });
    const stages = derivePipelineStages([
      root,
      // Standalone rows (newest first): a separate transcribe job and an
      // unlinked detect_faces job are recorded, but chain mode shows only
      // the API-declared chain stages and their linked rows.
      makeJob({ id: "standalone-transcribe", kind: "transcribe", status: "succeeded" }),
      makeJob({ id: "standalone-faces", kind: "detect_faces", status: "failed", params: {} }),
      makeJob({
        id: "root-1-detect_faces",
        kind: "detect_faces",
        status: "succeeded",
        params: { chain_job_id: "root-1" },
      }),
    ]);
    expect(stages.map((stage) => stage.kind)).toEqual(["detect_faces", "embed_voices"]);
    expect(stages.map((stage) => stage.status)).toEqual(["succeeded", "pending"]);
    expect(stages[0].job?.id).toBe("root-1-detect_faces");
    expect(stages.map((stage) => stage.kind)).not.toContain("transcribe");
  });
});

describe("jobKindDisplayLabel", () => {
  it("keeps registry labels and humanizes unknown kinds", () => {
    expect(jobKindDisplayLabel("detect_faces")).toBe("Detect faces");
    expect(jobKindDisplayLabel("mystery_kind")).toBe("Mystery kind");
    expect(jobKindDisplayLabel("")).toBe("Job");
  });
});

describe("formatJobDuration", () => {
  it("formats started-to-finished as a runtime", () => {
    expect(
      formatJobDuration({
        started_at: "2026-01-01T00:01:00Z",
        finished_at: "2026-01-01T00:02:30Z",
      }),
    ).toBe("1:30");
  });

  it("is null without both bounds or when finish precedes start", () => {
    expect(formatJobDuration({ started_at: null, finished_at: "2026-01-01T00:02:30Z" })).toBeNull();
    expect(
      formatJobDuration({
        started_at: "2026-01-01T00:03:00Z",
        finished_at: "2026-01-01T00:02:30Z",
      }),
    ).toBeNull();
  });
});

describe("formatRelativeTime", () => {
  it("buckets recent timestamps relative to the injected now", () => {
    expect(formatRelativeTime("2026-01-01T00:09:30Z", NOW)).toBe("30s ago");
    expect(formatRelativeTime("2026-01-01T00:08:00Z", NOW)).toBe("2m ago");
    expect(formatRelativeTime("2026-01-01T00:09:55Z", NOW)).toBe("just now");
  });

  it("is null for invalid, future, or over-30-day timestamps", () => {
    expect(formatRelativeTime("not-a-date", NOW)).toBeNull();
    expect(formatRelativeTime(null, NOW)).toBeNull();
    expect(formatRelativeTime("2026-01-01T00:20:00Z", NOW)).toBeNull();
    expect(formatRelativeTime("2025-01-01T00:00:00Z", NOW)).toBeNull();
  });
});

describe("JobStatusPill", () => {
  it("renders icon plus text for each known status", () => {
    const { container } = render(<JobStatusPill status="failed" />);
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(container.querySelector("svg")).not.toBeNull();
  });

  it("renders generic text for unknown and pending statuses", () => {
    render(
      <>
        <JobStatusPill status="pending" />
        <JobStatusPill status="something_else" />
      </>,
    );
    expect(screen.getByText("Pending")).toBeInTheDocument();
    expect(screen.getByText("Unknown")).toBeInTheDocument();
  });
});

describe("JobProgress", () => {
  it("is determinate with aria-valuenow when progress is finite", () => {
    render(<JobProgress job={makeJob({ status: "running", progress: 0.25 })} />);
    const bar = screen.getByRole("progressbar");
    expect(bar).toHaveAttribute("aria-valuenow", "25");
    expect(bar).toHaveAttribute("aria-valuetext", "25%");
  });

  it("is indeterminate when progress is not a finite number", () => {
    render(<JobProgress job={makeJob({ status: "running", progress: Number.NaN })} />);
    const bar = screen.getByRole("progressbar");
    expect(bar).not.toHaveAttribute("aria-valuenow");
    expect(bar.getAttribute("aria-valuetext")).toContain("not reported");
  });
});

describe("PipelineStages", () => {
  it("renders nothing when no jobs are recorded", () => {
    const { container } = render(<PipelineStages jobs={[]} />);
    expect(container.firstChild).toBeNull();
  });

  it("renders only the recorded stages with icon+text status", () => {
    render(<PipelineStages jobs={[makeJob({ kind: "transcribe", status: "succeeded" })]} />);
    const list = screen.getByRole("list", { name: "Pipeline stages" });
    expect(list.textContent).toContain("Transcribe episode");
    expect(list.textContent).toContain("Done");
    expect(screen.queryByText("Analyze episode")).not.toBeInTheDocument();
  });
});

describe("UpdatingIndicator", () => {
  it("shows only while updating", () => {
    const { rerender } = render(<UpdatingIndicator updating={false} />);
    expect(screen.queryByText(/Updating/)).not.toBeInTheDocument();
    rerender(<UpdatingIndicator updating={true} />);
    expect(screen.getByText(/Updating/)).toBeInTheDocument();
  });
});
