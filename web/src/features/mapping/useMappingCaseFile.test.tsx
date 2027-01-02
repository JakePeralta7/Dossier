import type { QueryClient } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { HttpResponse, http } from "msw";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { EPISODE_ID, makeMatch, makePerson, makeTurn, PERSON_ID } from "../../test/fixtures";
import { createTestQueryClient, TestQueryProvider } from "../../test/query";
import { serveReviewApi } from "../../test/review-api";
import { server } from "../../test/server";
import { EMPTY_DRAFT, type MappingCaseFile, useMappingCaseFile } from "./useMappingCaseFile";

const NEXT_EPISODE_ID = "99999999-9999-4999-8999-999999999999";

interface HookProps {
  id: string;
  completedJobs: string;
}

const turnA = makeTurn({ id: "turn-a", cluster: "SPEAKER_00", start_s: 0, end_s: 10 });
const turnB = makeTurn({ id: "turn-b", cluster: "SPEAKER_01", start_s: 20, end_s: 30 });

function renderCaseFile({
  id = EPISODE_ID,
  completedJobs = "",
  client = createTestQueryClient(),
}: {
  id?: string;
  completedJobs?: string;
  client?: QueryClient;
} = {}) {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <TestQueryProvider client={client}>{children}</TestQueryProvider>
  );
  return {
    client,
    ...renderHook<MappingCaseFile, HookProps>(
      (props) => useMappingCaseFile(props.id, props.completedJobs),
      { initialProps: { id, completedJobs }, wrapper },
    ),
  };
}

async function waitForCase(result: { current: MappingCaseFile }, subjectCount = 1): Promise<void> {
  await waitFor(() => {
    expect(result.current.subjects).toHaveLength(subjectCount);
    expect(result.current.selectedCluster).not.toBeNull();
  });
}

describe("useMappingCaseFile", () => {
  it("derives subjects, drafts and a selection from settled case-file data", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [turnA],
    });
    const { result } = renderCaseFile();
    await waitForCase(result);

    expect(result.current.episode?.id).toBe(EPISODE_ID);
    expect(result.current.showName).toBe("Late Night");
    expect(result.current.selectedCluster).toBe("SPEAKER_00");
    expect(result.current.drafts).toEqual({ SPEAKER_00: EMPTY_DRAFT });
    expect(result.current.coreLoading).toBe(false);
    expect(result.current.coreError).toBeFalsy();
  });

  it("keeps edited drafts for live clusters across a preserveDrafts load and drops dead ones", async () => {
    serveReviewApi({
      matches: [
        makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 }),
        makeMatch({ cluster: "SPEAKER_01", turn_count: 1, duration_s: 10 }),
      ],
      turns: [turnA, turnB],
    });
    const { result } = renderCaseFile();
    await waitForCase(result, 2);

    act(() => result.current.updateDraft("SPEAKER_00", { personId: PERSON_ID }));
    // SPEAKER_01 stops being a live cluster (no turn, no match row) before
    // the reload lands.
    server.use(
      http.get("/api/episodes/:id/turns", () =>
        HttpResponse.json({ items: [turnA], total: 1, limit: 500, offset: 0 }),
      ),
      http.get("/api/episodes/:id/matches", () =>
        HttpResponse.json([makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })]),
      ),
    );
    await act(async () => {
      await result.current.load({ preserveDrafts: true });
    });

    expect(result.current.drafts["SPEAKER_00"]?.personId).toBe(PERSON_ID);
    expect(result.current.drafts["SPEAKER_01"]).toBeUndefined();
  });

  it("rotates the selection to the next uncleared subject with after", async () => {
    serveReviewApi({ matches: [], turns: [turnA, turnB] });
    const { result } = renderCaseFile();
    await waitForCase(result, 2);
    expect(result.current.selectedCluster).toBe("SPEAKER_00");

    await act(async () => {
      await result.current.load({ after: "SPEAKER_00" });
    });

    expect(result.current.selectedCluster).toBe("SPEAKER_01");
  });

  it("clears the face selection with the explicit faceKeyAfter null sentinel", async () => {
    serveReviewApi({ matches: [makeMatch()], turns: [turnA] });
    const { result } = renderCaseFile();
    await waitFor(() => expect(result.current.faceClusters).toHaveLength(1));

    act(() => result.current.selectFaceCluster(result.current.faceClusters[0].key));
    expect(result.current.selectedFaceKey).toBe("fc1");

    await act(async () => {
      await result.current.load({ faceKeyAfter: null });
    });

    expect(result.current.selectedFaceKey).toBeNull();
  });

  it("resets drafts, dismissals, selection and mic prefills when the episode id changes", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "mic:host", turn_count: 1, duration_s: 10 })],
      turns: [makeTurn({ id: "turn-mic", cluster: "mic:host", start_s: 0, end_s: 10 })],
      people: [makePerson({ mics: [{ track_title: "host" }] })],
    });
    const { result, rerender } = renderCaseFile();
    await waitFor(() => expect(result.current.drafts["mic:host"]?.personId).toBe(PERSON_ID));

    // The mic prefill is cached for the session: a reload after the people
    // list stops matching keeps offering it.
    server.use(
      http.get("/api/people", () =>
        HttpResponse.json({ items: [], total: 0, limit: 500, offset: 0 }),
      ),
    );
    await act(async () => {
      await result.current.load({ preserveDrafts: true });
    });
    expect(result.current.drafts["mic:host"]?.personId).toBe(PERSON_ID);

    act(() => result.current.setDismissedClusters(new Set(["mic:host"])));
    act(() => result.current.selectFaceCluster("fc1"));

    rerender({ id: NEXT_EPISODE_ID, completedJobs: "" });

    await waitFor(() => expect(result.current.drafts["mic:host"]?.personId ?? "").toBe(""));
    expect(result.current.dismissedClusters.size).toBe(0);
    expect(result.current.selectedFaceKey).toBeNull();
    // The new episode's case file selects its first subject, not the old one.
    await waitFor(() => expect(result.current.selectedCluster).toBe("mic:host"));
  });

  it("does not apply mixed reconciliation when a required refetch fails after others updated", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [turnA],
    });
    const { result } = renderCaseFile();
    await waitForCase(result);

    // Turns refetch succeeds with new data, but required matches refetch fails.
    server.use(
      http.get("/api/episodes/:id/turns", () =>
        HttpResponse.json({ items: [turnA, turnB], total: 2, limit: 500, offset: 0 }),
      ),
      http.get("/api/episodes/:id/matches", () => HttpResponse.error()),
    );

    let loadError: unknown;
    await act(async () => {
      try {
        await result.current.load({ preserveDrafts: true, quiet: true });
      } catch (error) {
        loadError = error;
      }
    });

    expect(loadError).toBeTruthy();
    // Query cache may reflect the successful turns refetch, but reconciliation
    // must not run against mixed fresh/stale required data.
    expect(result.current.turns.map((turn) => turn.cluster)).toEqual(["SPEAKER_00", "SPEAKER_01"]);
    expect(result.current.drafts["SPEAKER_01"]).toBeUndefined();
    expect(result.current.selectedCluster).toBe("SPEAKER_00");
  });

  it("keeps completed-jobs background refresh failure non-fatal (no unhandled rejection)", async () => {
    serveReviewApi({ matches: [makeMatch()], turns: [turnA] });
    const { result, rerender } = renderCaseFile();
    await waitForCase(result);

    server.use(http.get("/api/episodes/:id/matches", () => HttpResponse.error()));
    rerender({ id: EPISODE_ID, completedJobs: "job-1" });

    await waitFor(() => {
      expect(result.current.coreError).toBeTruthy();
    });
    // Existing reconciled state remains visible.
    expect(result.current.selectedCluster).toBe("SPEAKER_00");
  });

  it("reloads the case file when completedJobs changes after the priming render", async () => {
    serveReviewApi({ matches: [makeMatch()], turns: [turnA] });
    const client = createTestQueryClient();
    const refetchQueries = vi.spyOn(client, "refetchQueries");
    const { result, rerender } = renderCaseFile({ client });
    await waitFor(() => expect(result.current.subjects).toHaveLength(1));
    expect(refetchQueries).not.toHaveBeenCalled();

    rerender({ id: EPISODE_ID, completedJobs: "job-1" });

    await waitFor(() => expect(refetchQueries).toHaveBeenCalled());
  });

  it("throws when a required core refetch fails so stale data is not reconciled as success", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [turnA],
    });
    const { result } = renderCaseFile();
    await waitForCase(result);

    server.use(http.get("/api/episodes/:id/matches", () => HttpResponse.error()));

    let loadError: unknown;
    await act(async () => {
      try {
        await result.current.load({ preserveDrafts: true, quiet: true });
      } catch (error) {
        loadError = error;
      }
    });

    expect(loadError).toBeTruthy();
    // Existing case-file state remains; no stale-success reconciliation.
    expect(result.current.selectedCluster).toBe("SPEAKER_00");
    expect(result.current.rows[0]?.cluster).toBe("SPEAKER_00");
  });

  it("ignores an older overlapping load so it cannot reconcile stale data", async () => {
    serveReviewApi({
      matches: [makeMatch({ cluster: "SPEAKER_00", turn_count: 1, duration_s: 10 })],
      turns: [turnA],
    });
    const { result } = renderCaseFile();
    await waitForCase(result);

    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    let calls = 0;
    server.use(
      http.get("/api/episodes/:id/matches", async () => {
        calls += 1;
        if (calls === 1) {
          await firstGate;
          return HttpResponse.json([
            makeMatch({
              cluster: "SPEAKER_00",
              person_id: "00000000-0000-0000-0000-0000000000aa",
              turn_count: 1,
              duration_s: 10,
            }),
          ]);
        }
        return HttpResponse.json([
          makeMatch({
            cluster: "SPEAKER_00",
            person_id: "00000000-0000-0000-0000-0000000000bb",
            turn_count: 1,
            duration_s: 10,
          }),
        ]);
      }),
    );

    let firstLoad!: Promise<unknown>;
    await act(async () => {
      firstLoad = result.current.load({ preserveDrafts: true, quiet: true });
    });
    let secondLoad!: Promise<unknown>;
    await act(async () => {
      secondLoad = result.current.load({ preserveDrafts: true, quiet: true });
    });
    releaseFirst();
    await act(async () => {
      await Promise.allSettled([firstLoad, secondLoad]);
    });

    expect(result.current.rows[0]?.person_id).toBe("00000000-0000-0000-0000-0000000000bb");
  });
});
