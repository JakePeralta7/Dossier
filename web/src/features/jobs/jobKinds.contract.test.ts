import { describe, expect, it } from "vitest";
import jobsPy from "../../../../app/api/schemas/jobs.py?raw";
import enumsPy from "../../../../app/core/enums.py?raw";
import tasksPy from "../../../../app/queue/tasks.py?raw";
import type { AnalysisJobKind } from "../../api/client";
import type { JobKind, JobStatus } from "../../api/types";
import {
  ANALYSIS_PANEL_KINDS,
  type BackendJobStatus,
  JOB_KIND_META,
  JOB_STAGE_ORDER,
  JOB_STATUS_META,
  type JobKindId,
  type JobKindMeta,
  jobKindMeta,
  jobStatusMeta,
} from "../../core/jobKinds";

/**
 * Contract between the backend task registry and the frontend presentation
 * registry. The transport kind is an open string, so this parse is the only
 * guard against drift: backend kinds come from the @register_task calls in
 * app/queue/tasks.py and backend statuses from the JobStatus literal in
 * app/api/schemas/jobs.py, which composes the members of the core
 * JobStatus StrEnum in app/core/enums.py. Adding a backend kind or status
 * without adding meta (or vice versa) fails here.
 */

type Equal<A, B> =
  (<G>() => G extends A ? 1 : 2) extends <G>() => G extends B ? 1 : 2 ? true : false;
type Expect<T extends true> = T;

// Type-level pins: the hand-kept transport aliases must stay identical to
// the registry-derived unions.
type JobKindMatchesRegistry = Expect<Equal<JobKind, JobKindId>>;
type JobStatusMatchesRegistry = Expect<Equal<JobStatus, BackendJobStatus>>;
type AnalysisJobKindMatchesRegistry = Expect<
  Equal<
    AnalysisJobKind,
    | "analyze_episode"
    | "detect_faces"
    | "diarize_episode"
    | "embed_voices"
    | "detect_asd"
    | "transcribe"
    | "filmcraft_render"
    | "filmcraft_export"
  >
>;

// Referenced by the pin test below so the aliases are actually evaluated.
const registryTypePins: readonly [
  JobKindMatchesRegistry,
  JobStatusMatchesRegistry,
  AnalysisJobKindMatchesRegistry,
] = [true, true, true];

function backendKinds(): string[] {
  return [...tasksPy.matchAll(/@register_task\(\s*"([^"]+)"/g)].map((match) => match[1]);
}

function coreStatusValues(): Map<string, string> {
  const block =
    /class JobStatus\(StrEnum\):\r?\n((?:[ \t]+\w+[ \t]*=[ \t]*"[^"]*"\r?\n?)+)/.exec(
      enumsPy,
    )?.[1] ?? "";
  const values = new Map<string, string>();
  for (const match of block.matchAll(/(\w+)[ \t]*=[ \t]*"([^"]*)"/g)) {
    values.set(match[1], match[2]);
  }
  return values;
}

function backendStatuses(): string[] {
  // The API literal composes CoreJobStatus members instead of repeating the
  // strings, so resolve every reference to its enum value. An unknown member
  // stays visible as "unresolved:<name>" and fails the contract below.
  const literal = /JobStatus\s*=\s*Literal\[([^\]]*)\]/.exec(jobsPy)?.[1] ?? "";
  const core = coreStatusValues();
  const statuses: string[] = [];
  for (const match of literal.matchAll(/(?:"([^"]+)"|CoreJobStatus\.(\w+))/g)) {
    const direct = match[1];
    const member = match[2];
    statuses.push(direct ?? core.get(member ?? "") ?? `unresolved:${member}`);
  }
  return statuses;
}

describe("job kind registry contract", () => {
  it("keeps the transport type aliases identical to the registry unions", () => {
    expect(registryTypePins).toEqual([true, true, true]);
  });

  it("parses every @register_task declaration (no silent regex undercount)", () => {
    // The registry regex above defines the expected set, so a kind it cannot
    // see would never be required. Pin the parse against the raw declaration
    // count as well.
    const declarations = [...tasksPy.matchAll(/@register_task\b/g)].length;
    expect(backendKinds()).toHaveLength(declarations);
  });

  it("covers exactly the backend @register_task kinds", () => {
    const kinds = backendKinds();
    expect(new Set(kinds).size).toBe(kinds.length);
    expect(Object.keys(JOB_KIND_META).sort()).toEqual([...kinds].sort());
  });

  it("gives every kind a non-empty label", () => {
    for (const meta of Object.values(JOB_KIND_META)) {
      expect(meta.label.length).toBeGreaterThan(0);
      // Dead meta dropped: no kind carries a cancellable flag (JobsPage
      // shows Cancel by status, and the backend TaskSpec has no such field).
      expect(meta).not.toHaveProperty("cancellable");
    }
  });

  it("keeps the canonical long labels for the kinds whose cards use short ones", () => {
    expect(JOB_KIND_META.diarize_episode.label).toBe("Diarize episode");
    expect(JOB_KIND_META.transcribe.label).toBe("Transcribe episode");
    expect(JOB_KIND_META.detect_asd.label).toBe("Detect active speaker");
  });

  it("orders pipeline stages by contiguous stageOrder indices", () => {
    const indices = JOB_STAGE_ORDER.map((kind) => (JOB_KIND_META[kind] as JobKindMeta).stageOrder);
    expect(indices).toEqual(JOB_STAGE_ORDER.map((_, index) => index));
    const staged = (Object.entries(JOB_KIND_META) as [JobKindId, JobKindMeta][])
      .filter(([, meta]) => meta.stageOrder != null)
      .sort((a, b) => (a[1].stageOrder ?? 0) - (b[1].stageOrder ?? 0))
      .map(([kind]) => kind);
    expect(JOB_STAGE_ORDER).toEqual(staged);
    // The exact pre-registry canonical order, pinned against renumbering.
    expect(JOB_STAGE_ORDER).toEqual([
      "transcribe",
      "diarize_episode",
      "detect_faces",
      "detect_asd",
      "detect_asd_program",
      "detect_asd_others",
      "backfill_asd_tracks",
      "embed_faces",
      "embed_voices",
      "analyze_episode",
      "export_labels",
      "filmcraft_build",
      "filmcraft_render",
      "filmcraft_export",
      "export_pensieve",
    ]);
  });

  it("marks exactly the UI-enqueueable kinds, each with label and icon", () => {
    const enqueueable = (Object.entries(JOB_KIND_META) as [JobKindId, JobKindMeta][])
      .filter(([, meta]) => meta.enqueueFrom === true)
      .map(([kind]) => kind)
      .sort();
    expect(enqueueable).toEqual(
      [
        "analyze_episode",
        "detect_asd",
        "diarize_episode",
        "detect_faces",
        "embed_voices",
        "filmcraft_export",
        "filmcraft_render",
        "transcribe",
      ].sort(),
    );
    for (const kind of enqueueable) {
      const meta = JOB_KIND_META[kind] as JobKindMeta;
      expect(meta.label.length).toBeGreaterThan(0);
      expect(meta.icon).toBeDefined();
    }
  });

  it("keeps the AnalysisPanel cards (order, short labels, copy) intact", () => {
    expect(ANALYSIS_PANEL_KINDS.map((entry) => entry.kind)).toEqual([
      "analyze_episode",
      "detect_faces",
      "diarize_episode",
      "embed_voices",
      "transcribe",
      "detect_asd",
    ]);
    expect(ANALYSIS_PANEL_KINDS.map((entry) => entry.label)).toEqual([
      "Analyze episode",
      "Detect faces",
      "Diarize",
      "Embed voices",
      "Transcribe",
      "Active speaker",
    ]);
    for (const entry of ANALYSIS_PANEL_KINDS) {
      expect(JOB_KIND_META[entry.kind].enqueueFrom).toBe(true);
      expect(entry.description.length).toBeGreaterThan(0);
    }
  });

  it("preserves the humanized unknown-kind fallback exactly", () => {
    expect(jobKindMeta("mystery_kind").label).toBe("Mystery kind");
    expect(jobKindMeta("").label).toBe("Job");
    expect(jobKindMeta("detect_faces").label).toBe("Detect faces");
    // Separator-only kinds (underscores/spaces/hyphens only) humanize to
    // nothing, so they keep the generic "Job" label exactly like "".
    expect(jobKindMeta("___").label).toBe("Job");
    expect(jobKindMeta("   ").label).toBe("Job");
    expect(jobKindMeta("_- -_").label).toBe("Job");
    // Hyphenated (and mixed-separator) unknown kinds humanize word-by-word
    // exactly like underscored ones.
    expect(jobKindMeta("mystery-kind").label).toBe("Mystery kind");
    expect(jobKindMeta("mystery-kind-chain").label).toBe("Mystery kind chain");
    expect(jobKindMeta("mystery_kind-x").label).toBe("Mystery kind x");
    // Fallback meta carries label only — the dead cancellable flag is gone.
    expect(Object.keys(jobKindMeta("___"))).toEqual(["label"]);
    expect(Object.keys(jobKindMeta("mystery-kind"))).toEqual(["label"]);
  });
});

describe("job status registry contract", () => {
  it("covers the backend statuses plus frontend-only pending", () => {
    const statuses = backendStatuses();
    expect(statuses).toHaveLength(5);
    expect(Object.keys(JOB_STATUS_META).sort()).toEqual([...statuses, "pending"].sort());
    for (const meta of Object.values(JOB_STATUS_META)) {
      expect(meta.label.length).toBeGreaterThan(0);
    }
  });

  it("keeps the exact status labels", () => {
    expect(
      Object.fromEntries(Object.entries(JOB_STATUS_META).map(([k, m]) => [k, m.label])),
    ).toEqual({
      queued: "Queued",
      running: "Running",
      succeeded: "Done",
      failed: "Failed",
      cancelled: "Cancelled",
      pending: "Pending",
    });
  });

  it("falls back to Unknown for unknown statuses", () => {
    expect(jobStatusMeta("paused").label).toBe("Unknown");
    expect(jobStatusMeta("pending").label).toBe("Pending");
  });
});
