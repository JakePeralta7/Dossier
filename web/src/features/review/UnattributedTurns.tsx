import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Badge } from "@ui";
import { useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";
import { QUERY_KEYS } from "../../api/query-keys";
import type { UnattributedTurn } from "../../api/types";

function clock(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(total / 60);
  const secs = total % 60;
  return `${minutes}:${String(secs).padStart(2, "0")}`;
}

function scoreText(score: number | null): string {
  return score === null ? "no score" : score.toFixed(2);
}

/**
 * Turns speaker resolution could not attribute to a person, with the
 * best-guess candidates from the evidence trail. One click assigns the
 * turn to a person as a manual override (kind=manual evidence), which
 * auto-resolution preserves across re-runs. Self-fetching like the
 * speaker audit; failure is a text-only unavailable note.
 */
export function UnattributedTurnsSection({
  episodeId,
  refreshKey = 0,
}: {
  episodeId: string;
  refreshKey?: number;
}) {
  const queryClient = useQueryClient();
  const turnsQuery = useQuery({
    queryKey: [...QUERY_KEYS.episodes.unattributedTurns(episodeId), refreshKey],
    queryFn: ({ signal }) => api.listUnattributedTurns(episodeId, 500, 0, signal),
    enabled: Boolean(episodeId),
    retry: false,
  });
  const rows: UnattributedTurn[] = turnsQuery.data?.items ?? [];
  const failed = turnsQuery.isError;
  const [assigningTurnId, setAssigningTurnId] = useState<string | null>(null);
  const [assignError, setAssignError] = useState<string | null>(null);
  const assignMut = useMutation({
    mutationFn: (vars: { turnId: string; personId: string }) =>
      api.assignTurnSpeaker(episodeId, vars.turnId, vars.personId),
  });
  const rerunMut = useMutation({
    mutationFn: () => api.runSpeakerResolution(episodeId),
  });
  const load = () => {
    void queryClient.invalidateQueries({
      queryKey: QUERY_KEYS.episodes.unattributedTurns(episodeId),
    });
  };

  const assign = async (turnId: string, personId: string) => {
    if (assigningTurnId) return;
    setAssigningTurnId(turnId);
    setAssignError(null);
    try {
      await assignMut.mutateAsync({ turnId, personId });
      load();
    } catch (err) {
      setAssignError(errorText(err, "Could not assign this turn."));
    } finally {
      setAssigningTurnId(null);
    }
  };

  const rerun = async () => {
    setAssignError(null);
    try {
      await rerunMut.mutateAsync();
      load();
    } catch (err) {
      setAssignError(errorText(err, "Could not re-run resolution."));
    }
  };

  return (
    <section
      aria-label="Unattributed turns"
      className="rounded-sm border border-border bg-bg-muted p-3"
    >
      <div className="flex items-center justify-between gap-2">
        <p className="case-meta">Unattributed turns</p>
        <button
          type="button"
          className="text-xs text-fg-muted underline"
          onClick={() => void rerun()}
        >
          Re-resolve
        </button>
      </div>
      <p className="mt-1 text-xs text-fg-muted">
        Turns no evidence kind could attribute. Assign one to apply a manual override that
        re-resolution preserves.
      </p>
      {assignError ? <p className="mt-2 text-sm text-danger-700">{assignError}</p> : null}
      {failed ? (
        <p className="mt-2 text-sm text-fg-muted">Unattributed turns unavailable</p>
      ) : rows.length === 0 ? (
        <p className="mt-2 text-sm text-fg-muted">No unattributed turns</p>
      ) : (
        <ul className="mt-2 space-y-3">
          {rows.map((row) => (
            <li key={row.turn_id} className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm text-fg">
                  {clock(row.start_s)}–{clock(row.end_s)}
                </span>
                <Badge variant="neutral">{row.cluster}</Badge>
              </div>
              {row.snippet ? (
                <p className="mt-1 truncate text-sm text-fg-muted">{row.snippet}</p>
              ) : null}
              {row.candidates.length > 0 ? (
                <div className="mt-1 flex flex-wrap gap-1">
                  {row.candidates.map((candidate) => (
                    <button
                      key={`${candidate.person_id}:${candidate.kind}`}
                      type="button"
                      className="rounded-sm border border-border px-2 py-1 text-xs text-fg"
                      disabled={assigningTurnId !== null}
                      onClick={() => void assign(row.turn_id, candidate.person_id)}
                    >
                      Assign to {candidate.person_name} ({scoreText(candidate.score)}{" "}
                      {candidate.kind})
                    </button>
                  ))}
                </div>
              ) : (
                <p className="mt-1 text-xs text-fg-muted">No candidates from the evidence trail.</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
