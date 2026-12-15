import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button, cn, Dialog } from "@ui";
import { User } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api/client";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Subject } from "./types";

export interface MergeDialogProps {
  open: boolean;
  episodeId: string;
  subjects: Subject[];
  currentCluster: string;
  onOpenChange: (open: boolean) => void;
  onMerged: (intoCluster: string) => void;
}

function MiniFace({ trackId }: { trackId: string | null }) {
  const [failed, setFailed] = useState(false);
  if (!trackId || failed) {
    return (
      <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-sm bg-bg-muted text-fg-subtle">
        <User size={20} aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={api.faceThumbUrl(trackId)}
      alt=""
      loading="lazy"
      className="h-12 w-12 shrink-0 rounded-sm object-cover"
      onError={() => setFailed(true)}
    />
  );
}

/**
 * "Merge with…": merge the current subject into another one. The list is
 * the episode's other subjects with their face and tentative name, so the
 * choice is made on evidence rather than raw cluster ids. The server still
 * refuses to merge two clusters confirmed to different people; its detail is
 * shown inline.
 */
export function MergeDialog({
  open,
  episodeId,
  subjects,
  currentCluster,
  onOpenChange,
  onMerged,
}: MergeDialogProps) {
  const queryClient = useQueryClient();
  const [target, setTarget] = useState("");
  const [merging, setMerging] = useState(false);
  const mergeMut = useMutation({
    mutationFn: (intoCluster: string) => api.mergeClusters(episodeId, currentCluster, intoCluster),
  });
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setTarget("");
      setError(null);
      setMerging(false);
    }
  }, [open]);

  const others = subjects.filter((subject) => subject.cluster !== currentCluster);
  const current = subjects.find((subject) => subject.cluster === currentCluster) ?? null;
  const targetSubject = others.find((subject) => subject.cluster === target) ?? null;

  const merge = async () => {
    if (!target) return;
    setMerging(true);
    setError(null);
    try {
      await mergeMut.mutateAsync(target);
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.episodes.matches(episodeId) });
      onMerged(target);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not merge the subjects.");
    } finally {
      setMerging(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Merge with…"
      description={
        current
          ? `${current.code} and its turns are merged into the subject you choose; that subject keeps the resulting match. Merge is refused if both are confirmed to different people.`
          : "Merge this subject into another one. Merge is refused if both are confirmed to different people."
      }
      footer={
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={() => void merge()} loading={merging} disabled={!targetSubject}>
            {targetSubject ? `Merge into ${targetSubject.code}` : "Merge"}
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {others.length === 0 ? (
          <p className="text-sm text-fg-muted">
            There is no other subject in this episode to merge into.
          </p>
        ) : (
          <fieldset>
            <legend className="sr-only">Merge target</legend>
            <div className="space-y-2">
              {others.map((subject) => {
                const selected = subject.cluster === target;
                return (
                  <label
                    key={subject.cluster}
                    className={cn(
                      "flex w-full cursor-pointer items-center gap-3 rounded-md border p-2 transition-colors duration-fast has-[:focus-visible]:ring-1 has-[:focus-visible]:ring-accent-500/40",
                      selected
                        ? "border-accent-500 bg-bg-muted"
                        : "border-border hover:bg-bg-muted",
                    )}
                  >
                    <input
                      type="radio"
                      name="merge-target"
                      value={subject.cluster}
                      checked={selected}
                      onChange={() => setTarget(subject.cluster)}
                      // One tab stop for the group: the checked radio, or
                      // the first while nothing is chosen yet.
                      tabIndex={subject.cluster === (target || others[0]?.cluster) ? 0 : -1}
                      className="h-4 w-4 shrink-0 accent-accent-500"
                    />
                    <MiniFace trackId={subject.faceTrackId} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-medium text-fg">
                        {subject.personName
                          ? `${subject.personName}${subject.confirmed ? "" : " (unconfirmed)"}`
                          : subject.code}
                      </span>
                      <span className="block truncate text-xs text-fg-muted">
                        {subject.code} · {subject.turnCount}{" "}
                        {subject.turnCount === 1 ? "turn" : "turns"}
                      </span>
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        )}

        {error ? (
          <p role="alert" className="text-sm text-danger-700">
            {error}
          </p>
        ) : null}
      </div>
    </Dialog>
  );
}
