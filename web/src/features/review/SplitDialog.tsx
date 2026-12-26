import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button, CheckboxField, Dialog, Field, Input } from "@ui";
import { useEffect, useId, useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";
import { formatDuration, formatTimestamp } from "../../api/format";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Subject } from "./types";

export interface SplitDialogProps {
  open: boolean;
  episodeId: string;
  subject: Subject;
  onOpenChange: (open: boolean) => void;
  onSplit: (newCluster: string) => void;
}

/**
 * Turn rows revealed at a time. "Show more turns" grows the window by this
 * many rows, so every turn stays reachable without rendering them all upfront.
 */
const PAGE_SIZE = 100;

/**
 * "Split subject…": move chosen turns of the current subject into a new
 * cluster. The new subject starts unconfirmed (no person or face), so the
 * reviewer identifies it again. The server refuses empty selections, turns
 * from another cluster and taken names; its detail is shown inline.
 */
export function SplitDialog({ open, episodeId, subject, onOpenChange, onSplit }: SplitDialogProps) {
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [revealedCount, setRevealedCount] = useState(PAGE_SIZE);
  const [newClusterName, setNewClusterName] = useState("");
  const queryClient = useQueryClient();
  const [splitting, setSplitting] = useState(false);
  const splitMut = useMutation({
    mutationFn: (vars: { turnIds: string[]; newCluster?: string }) =>
      api.splitCluster(episodeId, subject.cluster, vars.turnIds, vars.newCluster),
  });
  const [error, setError] = useState<string | null>(null);
  const idPrefix = useId().replace(/:/g, "");

  useEffect(() => {
    if (open) {
      setSelectedIds(new Set());
      setRevealedCount(PAGE_SIZE);
      setNewClusterName("");
      setError(null);
      setSplitting(false);
    }
  }, [open, subject.cluster]);

  const visibleTurns = subject.turns.slice(0, revealedCount);
  // Derived from the full listing (not just the revealed window) so the
  // count and payload stay in listing order and survive reveal steps.
  const selectedTurnIds = subject.turns
    .filter((turn) => selectedIds.has(turn.id))
    .map((turn) => turn.id);

  const toggleTurn = (turnId: string, checked: boolean) => {
    setSelectedIds((current) => {
      const next = new Set(current);
      if (checked) next.add(turnId);
      else next.delete(turnId);
      return next;
    });
  };

  const split = async () => {
    if (selectedTurnIds.length === 0) return;
    setSplitting(true);
    setError(null);
    try {
      const result = await splitMut.mutateAsync({
        turnIds: selectedTurnIds,
        newCluster: newClusterName.trim() || undefined,
      });
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.matches(episodeId) });
      onSplit(result.cluster);
      onOpenChange(false);
    } catch (err) {
      setError(errorText(err, "Could not split the subject."));
    } finally {
      setSplitting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Split subject…"
      description={`${subject.code} turns you choose move into a new, unconfirmed subject; ${subject.code} keeps the turns you leave behind.`}
      footer={
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            onClick={() => void split()}
            loading={splitting}
            disabled={selectedTurnIds.length === 0}
          >
            Split subject
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {subject.turns.length === 0 ? (
          <p className="text-sm text-fg-muted">This subject has no turns to split.</p>
        ) : (
          <>
            <div className="flex items-baseline justify-between gap-2">
              <p className="text-sm font-medium text-fg">Turns to split</p>
              <p aria-live="polite" className="text-xs text-fg-muted">
                {selectedTurnIds.length} selected
              </p>
            </div>
            <fieldset
              aria-label="Turns to split"
              className="max-h-64 min-w-0 space-y-2 overflow-y-auto rounded-sm border border-border bg-bg-muted p-3"
            >
              {visibleTurns.map((turn, index) => {
                const range = `${formatTimestamp(turn.start_s)}–${formatTimestamp(turn.end_s)}`;
                const duration = formatDuration(Math.max(0, turn.end_s - turn.start_s));
                return (
                  <CheckboxField
                    key={turn.id}
                    id={`${idPrefix}-turn-${turn.id}`}
                    label={`Turn ${index + 1}: ${range} · ${duration}`}
                    checked={selectedIds.has(turn.id)}
                    onChange={(checked) => toggleTurn(turn.id, checked)}
                  />
                );
              })}
            </fieldset>
            {subject.turns.length > PAGE_SIZE ? (
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs text-fg-muted">
                  Showing {visibleTurns.length} of {subject.turns.length} turns.
                </p>
                {visibleTurns.length < subject.turns.length ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setRevealedCount((current) => current + PAGE_SIZE)}
                  >
                    Show more turns
                  </Button>
                ) : null}
              </div>
            ) : null}
          </>
        )}

        <Field label="New subject name (optional)" hint="Leave blank for an automatic name.">
          <Input
            value={newClusterName}
            onChange={(event) => setNewClusterName(event.target.value)}
          />
        </Field>

        {error ? (
          <p role="alert" className="text-sm text-danger-700">
            {error}
          </p>
        ) : null}
      </div>
    </Dialog>
  );
}
