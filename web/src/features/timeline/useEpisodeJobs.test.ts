import { describe, expect, it } from "vitest";
import { makeJob } from "../../test/fixtures";
import type { Job } from "../../api/types";
import {
  chainStageRows,
  chainStagesOf,
  isAnalysisChainRoot,
  isResumableChainRoot,
  latestChainRoot,
} from "./useEpisodeJobs";

const ROOT_ID = "root-1";
const OTHER_ROOT_ID = "root-2";

function chainRoot(overrides: Partial<Job> = {}): Job {
  return makeJob({
    id: ROOT_ID,
    kind: "analyze_episode",
    status: "running",
    progress: 0.25,
    params: {
      include_asd: true,
      chain_stages: ["detect_faces", "diarize_episode", "embed_voices"],
    },
    ...overrides,
  });
}

function stageRow(kind: string, rootId: string, overrides: Partial<Job> = {}): Job {
  return makeJob({
    id: `${rootId}-${kind}`,
    kind,
    status: "queued",
    progress: 0,
    params: { chain_job_id: rootId },
    ...overrides,
  });
}

describe("isAnalysisChainRoot", () => {
  it("detects a chain root by kind + chain_stages params", () => {
    expect(isAnalysisChainRoot(chainRoot())).toBe(true);
  });

  it("never misclassifies a legacy pre-chain analyze_episode row", () => {
    expect(isAnalysisChainRoot(makeJob({ kind: "analyze_episode", params: {} }))).toBe(false);
    expect(
      isAnalysisChainRoot(makeJob({ kind: "analyze_episode", params: { include_asd: true } })),
    ).toBe(false);
  });

  it("requires the kind and an array chain_stages", () => {
    expect(isAnalysisChainRoot(stageRow("detect_faces", ROOT_ID))).toBe(false);
    expect(
      isAnalysisChainRoot(makeJob({ kind: "analyze_episode", params: { chain_stages: "x" } })),
    ).toBe(false);
  });
});

describe("chainStagesOf", () => {
  it("returns the stored stage kinds, dropping non-strings", () => {
    const root = chainRoot({
      params: { chain_stages: ["detect_faces", 7, null, "embed_voices"] },
    });
    expect(chainStagesOf(root)).toEqual(["detect_faces", "embed_voices"]);
    expect(chainStagesOf(makeJob({ params: {} }))).toEqual([]);
  });
});

describe("latestChainRoot", () => {
  it("returns the newest chain root in a newest-first list", () => {
    const newer = chainRoot({ id: "root-new" });
    const older = chainRoot({ id: ROOT_ID });
    const legacy = makeJob({ id: "legacy", kind: "analyze_episode", params: {} });
    // A legacy row newer than the root does not shadow it.
    expect(latestChainRoot([legacy, older])?.id).toBe(ROOT_ID);
    expect(latestChainRoot([newer, older])?.id).toBe("root-new");
  });

  it("returns null when no chain root exists", () => {
    expect(latestChainRoot([])).toBeNull();
    expect(latestChainRoot([stageRow("detect_faces", ROOT_ID)])).toBeNull();
  });
});

describe("isResumableChainRoot", () => {
  it("is true only for a failed chain root", () => {
    expect(isResumableChainRoot(chainRoot({ status: "failed" }))).toBe(true);
    expect(isResumableChainRoot(chainRoot({ status: "succeeded" }))).toBe(false);
    expect(isResumableChainRoot(chainRoot({ status: "cancelled" }))).toBe(false);
    expect(isResumableChainRoot(chainRoot({ status: "running" }))).toBe(false);
    expect(isResumableChainRoot(null)).toBe(false);
    expect(isResumableChainRoot(undefined)).toBe(false);
  });

  it("is false for a failed legacy analyze row (restart, not resume)", () => {
    const legacy = makeJob({ kind: "analyze_episode", status: "failed", params: {} });
    expect(isResumableChainRoot(legacy)).toBe(false);
  });
});

describe("chainStageRows", () => {
  it("returns only rows linked to the root, across mixed chains", () => {
    const root = chainRoot();
    const jobs = [
      stageRow("detect_faces", ROOT_ID),
      stageRow("detect_faces", OTHER_ROOT_ID),
      makeJob({ id: "standalone", kind: "detect_faces", params: {} }),
      stageRow("diarize_episode", ROOT_ID),
    ];
    expect(chainStageRows(jobs, root).map((job) => job.id)).toEqual([
      `${ROOT_ID}-detect_faces`,
      `${ROOT_ID}-diarize_episode`,
    ]);
  });
});
