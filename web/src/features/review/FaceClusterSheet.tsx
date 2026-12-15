import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  Combobox,
  type ComboboxOption,
  cn,
  Dialog,
} from "@ui";
import { Check, Combine, ImageOff, Split, X } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { api } from "../../api/client";
import { formatTimestamp } from "../../api/format";
import { QUERY_KEYS } from "../../api/query-keys";
import type {
  FaceCluster,
  FaceClusterSuggestion,
  FaceConflict,
  FaceTrack,
  Person,
  Source,
} from "../../api/types";
import {
  faceAssignmentMethodLabel,
  faceClusterLabel,
  faceClusterStatus,
  matchStrengthLabel,
} from "./review";

function metric(value: number | null | undefined): string | null {
  return value !== null && value !== undefined && Number.isFinite(value) ? value.toFixed(3) : null;
}

function quality(value: number): string {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

function MiniFace({ trackId }: { trackId: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-sm bg-bg-muted text-fg-subtle">
        <ImageOff size={20} aria-hidden="true" />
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

function MemberThumb({ trackId }: { trackId: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className="flex h-full w-full items-center justify-center bg-bg-muted text-fg-subtle">
        <ImageOff size={20} aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={api.faceThumbUrl(trackId)}
      alt=""
      loading="lazy"
      className="h-full w-full object-cover"
      onError={() => setFailed(true)}
    />
  );
}

export interface FaceClusterMergeDialogProps {
  open: boolean;
  episodeId: string;
  clusters: FaceCluster[];
  currentKey: string;
  onOpenChange: (open: boolean) => void;
  onMerged: (newKey: string) => void;
}

/**
 * "Merge with…" for face clusters: must-link grouping only. Grouping never
 * assigns a person; the server refuses merges across a shared frame and its
 * detail is shown inline.
 */
export function FaceClusterMergeDialog({
  open,
  episodeId,
  clusters,
  currentKey,
  onOpenChange,
  onMerged,
}: FaceClusterMergeDialogProps) {
  const queryClient = useQueryClient();
  const [target, setTarget] = useState("");
  const [merging, setMerging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mergeMut = useMutation({
    mutationFn: (intoKey: string) => api.mergeFaceClusters(episodeId, currentKey, intoKey),
  });

  useEffect(() => {
    if (open) {
      setTarget("");
      setError(null);
      setMerging(false);
    }
  }, [open]);

  const others = clusters.filter((cluster) => cluster.key !== currentKey);
  const currentLabel = faceClusterLabel(currentKey);
  const targetCluster = others.find((cluster) => cluster.key === target) ?? null;

  const merge = async () => {
    if (!target) return;
    setMerging(true);
    setError(null);
    try {
      const result = await mergeMut.mutateAsync(target);
      await queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.episodes.faceClusters(episodeId),
      });
      onMerged(result.key);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not merge the face clusters.");
    } finally {
      setMerging(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Merge with…"
      description={`${currentLabel} is grouped with the face cluster you choose. Grouping only — no person is assigned by a merge.`}
      footer={
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={() => void merge()} loading={merging} disabled={!targetCluster}>
            {targetCluster ? `Merge into ${faceClusterLabel(targetCluster.key)}` : "Merge"}
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {others.length === 0 ? (
          <p className="text-sm text-fg-muted">
            There is no other face cluster in this episode to merge with.
          </p>
        ) : (
          <fieldset>
            <legend className="sr-only">Merge target</legend>
            <div className="space-y-2">
              {others.map((cluster) => {
                const selected = cluster.key === target;
                const label = faceClusterLabel(cluster.key);
                return (
                  <label
                    key={cluster.key}
                    className={cn(
                      "flex w-full cursor-pointer items-center gap-3 rounded-md border p-2 transition-colors duration-fast has-[:focus-visible]:ring-1 has-[:focus-visible]:ring-accent-500/40",
                      selected
                        ? "border-accent-500 bg-bg-muted"
                        : "border-border hover:bg-bg-muted",
                    )}
                  >
                    <input
                      type="radio"
                      name="face-cluster-merge-target"
                      value={cluster.key}
                      checked={selected}
                      onChange={() => setTarget(cluster.key)}
                      // One tab stop for the group: the checked radio, or
                      // the first while nothing is chosen yet.
                      tabIndex={cluster.key === (target || others[0]?.key) ? 0 : -1}
                      className="h-4 w-4 shrink-0 accent-accent-500"
                    />
                    <MiniFace trackId={cluster.representative_track_id} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-medium text-fg">
                        {label}
                        {cluster.person_name ? ` · ${cluster.person_name}` : ""}
                      </span>
                      <span className="block truncate text-xs text-fg-muted">
                        {cluster.person_name ?? "Unidentified"} · {cluster.track_ids.length}{" "}
                        {cluster.track_ids.length === 1 ? "track" : "tracks"}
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

export interface FaceClusterSplitDialogProps {
  open: boolean;
  episodeId: string;
  cluster: FaceCluster;
  tracks: FaceTrack[];
  sources: Source[];
  onOpenChange: (open: boolean) => void;
  onSplit: (newKey: string) => void;
}

/**
 * "Split…" for face clusters: move chosen member tracks into their own new
 * cluster. The split-off tracks start unassigned.
 */
export function FaceClusterSplitDialog({
  open,
  episodeId,
  cluster,
  tracks,
  sources,
  onOpenChange,
  onSplit,
}: FaceClusterSplitDialogProps) {
  const queryClient = useQueryClient();
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [splitting, setSplitting] = useState(false);
  const splitMut = useMutation({
    mutationFn: (trackIds: string[]) => api.splitFaceCluster(episodeId, cluster.key, trackIds),
  });
  const [error, setError] = useState<string | null>(null);
  const idPrefix = useId().replace(/:/g, "");

  useEffect(() => {
    if (open) {
      setSelectedIds(new Set());
      setSplitting(false);
      setError(null);
    }
  }, [open, cluster.key]);

  const trackById = new Map(tracks.map((track) => [track.id, track]));
  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const members = cluster.track_ids
    .map((trackId) => trackById.get(trackId))
    .filter((track): track is FaceTrack => track !== undefined);
  const selectedTrackIds = members
    .filter((track) => selectedIds.has(track.id))
    .map((track) => track.id);
  const canSplit = selectedTrackIds.length > 0 && selectedTrackIds.length < members.length;

  const toggleTrack = (trackId: string, checked: boolean) => {
    setSelectedIds((current) => {
      const next = new Set(current);
      if (checked) next.add(trackId);
      else next.delete(trackId);
      return next;
    });
  };

  const split = async () => {
    if (!canSplit) return;
    setSplitting(true);
    setError(null);
    try {
      const result = await splitMut.mutateAsync(selectedTrackIds);
      await queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.episodes.faceClusters(episodeId),
      });
      onSplit(result.key);
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not split the face cluster.");
    } finally {
      setSplitting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Split face cluster…"
      description={`${faceClusterLabel(cluster.key)} tracks you choose move into a new, unassigned face cluster; ${faceClusterLabel(cluster.key)} keeps the rest.`}
      footer={
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={() => void split()} loading={splitting} disabled={!canSplit}>
            Split face cluster
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        {members.length === 0 ? (
          <p className="text-sm text-fg-muted">This face cluster has no tracks to split.</p>
        ) : (
          <>
            <div className="flex items-baseline justify-between gap-2">
              <p className="text-sm font-medium text-fg">Tracks to split off</p>
              <p aria-live="polite" className="text-xs text-fg-muted">
                {selectedTrackIds.length} selected
              </p>
            </div>
            <fieldset
              aria-label="Tracks to split off"
              className="max-h-64 min-w-0 space-y-2 overflow-y-auto rounded-sm border border-border bg-bg-muted p-3"
            >
              {members.map((track) => {
                const angleKey = sourceById.get(track.source_id)?.key ?? "Unknown camera";
                return (
                  <CheckboxField
                    key={track.id}
                    id={`${idPrefix}-track-${track.id}`}
                    label={`Track at ${formatTimestamp(track.start_s)} · ${angleKey} · quality ${quality(track.quality)}`}
                    checked={selectedIds.has(track.id)}
                    onChange={(checked) => toggleTrack(track.id, checked)}
                  />
                );
              })}
            </fieldset>
          </>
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

export interface FaceClusterSheetProps {
  cluster: FaceCluster;
  clusters: FaceCluster[];
  suggestions: FaceClusterSuggestion[];
  conflicts: FaceConflict[];
  people: Person[];
  tracks: FaceTrack[];
  sources: Source[];
  excludedTrackIds: string[];
  episodeId: string;
  saving: boolean;
  error: string | null;
  onStampAssignment: (personId: string) => void;
  onWithdrawAssignment: () => void;
  onEnrolExemplar: (personId: string) => void;
  onExcludeTrack: (trackId: string, excluded: boolean) => void;
  /** One-click suggestion merge, executed under the page save slot. */
  onMergeSuggestion: (intoKey: string) => Promise<void>;
  /** A merge/split already happened elsewhere; reload in the page and land on `newKey`. */
  onGroupingChanged: (newKey: string | null, message: string) => Promise<void>;
}

/**
 * One face cluster's file page: members grouped by camera, the person
 * assignment (stamp/withdraw), merge/split grouping actions, advisory merge
 * suggestions with their reasons, and per-track exclusion. Grouping (merge,
 * split) never assigns a person; only the assignment stamp does.
 */
export function FaceClusterSheet({
  cluster,
  clusters,
  suggestions,
  conflicts,
  people,
  tracks,
  sources,
  excludedTrackIds,
  episodeId,
  saving,
  error,
  onStampAssignment,
  onWithdrawAssignment,
  onEnrolExemplar,
  onExcludeTrack,
  onMergeSuggestion,
  onGroupingChanged,
}: FaceClusterSheetProps) {
  const [personId, setPersonId] = useState(cluster.person_id ?? "");
  const [mergeOpen, setMergeOpen] = useState(false);
  const [splitOpen, setSplitOpen] = useState(false);
  // Spinner identity only; the page save slot (`saving`) owns the write.
  const [mergingSuggestion, setMergingSuggestion] = useState<string | null>(null);

  // Keys are recomputed server-side, so this sheet can be re-pointed at a
  // different cluster under the same key string. Whenever the cluster's
  // identity (key, membership) or its filed person changes, resync the
  // draft from the filed assignment instead of stamping a stale choice.
  const membership = cluster.track_ids.join(",");
  useEffect(() => {
    setPersonId(cluster.person_id ?? "");
  }, [cluster.key, cluster.person_id, membership]);
  const label = faceClusterLabel(cluster.key);
  const status = faceClusterStatus(cluster);

  const trackById = new Map(tracks.map((track) => [track.id, track]));
  const sourceById = new Map(sources.map((source) => [source.id, source]));
  const members = cluster.track_ids
    .map((trackId) => trackById.get(trackId))
    .filter((track): track is FaceTrack => track !== undefined);
  const excludedTracks = excludedTrackIds
    .map((trackId) => trackById.get(trackId))
    .filter((track): track is FaceTrack => track !== undefined);

  const groupsByCamera = new Map<string, FaceTrack[]>();
  for (const track of members) {
    const angleKey = sourceById.get(track.source_id)?.key ?? "Unknown camera";
    const bucket = groupsByCamera.get(angleKey);
    if (bucket) bucket.push(track);
    else groupsByCamera.set(angleKey, [track]);
  }
  const orderedCameras = [
    ...cluster.source_keys.filter((key) => groupsByCamera.has(key)),
    ...[...groupsByCamera.keys()].filter((key) => !cluster.source_keys.includes(key)),
  ];

  const ownConflicts = conflicts.filter((conflict) =>
    conflict.track_ids.some((trackId) => cluster.track_ids.includes(trackId)),
  );
  const ownSuggestions = suggestions.filter(
    (suggestion) => suggestion.left_key === cluster.key || suggestion.right_key === cluster.key,
  );

  const options: ComboboxOption[] = [
    {
      value: "",
      label: "Unassigned",
      description: "Clear the draft selection",
    },
    ...people.map((person) => ({
      value: person.id,
      label: person.name,
      description: person.role || undefined,
    })),
  ];

  const alreadyStamped = cluster.confirmed && personId.trim() === (cluster.person_id ?? "");
  const canStamp = personId.trim().length > 0 && !alreadyStamped && !saving;

  // Routed through the page handler, which holds the save slot for the
  // whole write+reload: every sheet action stays disabled in flight, so no
  // concurrent action can act on keys the merge is about to renumber.
  const mergeSuggestion = async (suggestion: FaceClusterSuggestion) => {
    if (saving) return;
    const otherKey =
      suggestion.left_key === cluster.key ? suggestion.right_key : suggestion.left_key;
    setMergingSuggestion(otherKey);
    try {
      await onMergeSuggestion(otherKey);
    } finally {
      setMergingSuggestion(null);
    }
  };

  return (
    <section className="case-sheet" aria-label={`${label} face cluster`}>
      <header className="case-sheet-header flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="case-meta">{label}</p>
          <h2 className="mt-1 flex items-center gap-2 text-section-title text-fg">
            <span className="truncate">{cluster.person_name ?? "Unidentified"}</span>
          </h2>
          <p className="case-meta mt-1">
            {cluster.track_ids.length} {cluster.track_ids.length === 1 ? "track" : "tracks"} ·{" "}
            {cluster.source_keys.length} {cluster.source_keys.length === 1 ? "camera" : "cameras"}
            {cluster.embedding_ready ? "" : " · embeddings not ready"}
          </p>
        </div>
        <Badge variant={status.variant}>{status.label}</Badge>
      </header>

      <div className="space-y-4">
        {ownConflicts.length > 0 ? (
          <Alert variant="warning">
            Conflict: a merged pair of tracks was seen in the same frame, so they cannot be one
            face. Split this cluster or exclude a track to resolve it.
          </Alert>
        ) : null}
        {cluster.mixed ? (
          <Alert variant="warning">
            Mixed assignment: tracks in this cluster point at different people. Split it before
            stamping.
          </Alert>
        ) : null}
        {error ? <Alert variant="danger">{error}</Alert> : null}

        <Card variant="bordered" padding="none">
          <CardHeader title="Person assignment" />
          <CardBody>
            <div className="space-y-3">
              <Combobox
                label="Person"
                options={options}
                value={personId}
                onChange={setPersonId}
                placeholder="Unassigned"
                emptyMessage="No people in the roster"
              />
              <p className="text-xs text-fg-muted">
                {cluster.person_id
                  ? `Recorded: ${cluster.person_name ?? "Unknown person"} (${cluster.confirmed ? "confirmed" : "unconfirmed"})`
                  : "No person assigned yet."}
              </p>
              {cluster.assignment_method === "auto" && cluster.auto_score != null ? (
                <p className="text-xs text-fg-muted">
                  Auto-assigned
                  {matchStrengthLabel(cluster.auto_score, cluster.auto_margin)
                    ? ` · ${matchStrengthLabel(cluster.auto_score, cluster.auto_margin)}`
                    : ""}{" "}
                  · score {cluster.auto_score.toFixed(3)}
                  {cluster.auto_margin != null ? ` · margin ${cluster.auto_margin.toFixed(3)}` : ""}
                  {cluster.mic_lift != null ? ` · mic lift ${cluster.mic_lift.toFixed(3)}` : ""}
                  {` · ASD votes ${cluster.asd_votes ?? 0}`}
                </p>
              ) : cluster.assignment_method === "enrol" ? (
                <p className="text-xs text-fg-muted">Enrolled as exemplar (seed).</p>
              ) : faceAssignmentMethodLabel(cluster.assignment_method) ? (
                <p className="text-xs text-fg-muted">
                  {faceAssignmentMethodLabel(cluster.assignment_method)}.
                </p>
              ) : null}{" "}
              <div className="flex flex-wrap gap-2">
                <Button
                  onClick={() => onStampAssignment(personId.trim())}
                  disabled={!canStamp}
                  loading={saving}
                  startIcon={<Check size={16} aria-hidden="true" />}
                >
                  Stamp assignment
                </Button>
                <Button
                  variant="secondary"
                  onClick={() => onEnrolExemplar(personId.trim())}
                  disabled={!personId.trim() || saving}
                >
                  Enrol exemplar
                </Button>{" "}
                {cluster.person_id ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    startIcon={<X size={14} aria-hidden="true" />}
                    onClick={onWithdrawAssignment}
                    disabled={saving}
                  >
                    Withdraw assignment
                  </Button>
                ) : null}
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setMergeOpen(true)}
                  disabled={saving}
                >
                  <Combine size={14} /> Merge with…
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setSplitOpen(true)}
                  disabled={saving}
                >
                  <Split size={14} /> Split…
                </Button>
              </div>
            </div>
          </CardBody>
        </Card>

        <Card variant="bordered" padding="none">
          <CardHeader
            title="Member tracks"
            description="Grouped by camera. Exclude a phantom track to take it out of clustering."
          />
          <CardBody>
            <div className="space-y-4">
              {orderedCameras.map((angleKey) => (
                <div key={angleKey} className="space-y-2">
                  <p className="case-meta break-words">{angleKey}</p>
                  <fieldset
                    aria-label={`Tracks from ${angleKey}`}
                    className="grid min-w-0 grid-cols-3 gap-2 sm:grid-cols-4"
                  >
                    {(groupsByCamera.get(angleKey) ?? []).map((track) => (
                      <div
                        key={track.id}
                        className="overflow-hidden rounded-sm border border-border"
                      >
                        <span className="block aspect-square overflow-hidden bg-bg-muted">
                          <MemberThumb trackId={track.id} />
                        </span>
                        <span className="block space-y-1 p-2">
                          <span className="case-meta block">
                            {formatTimestamp(track.start_s)} · quality {quality(track.quality)}
                          </span>
                          <Button
                            variant="ghost"
                            size="xs"
                            disabled={saving}
                            aria-label={`Exclude track at ${formatTimestamp(track.start_s)} from ${label}`}
                            onClick={() => onExcludeTrack(track.id, true)}
                          >
                            Exclude track
                          </Button>
                        </span>
                      </div>
                    ))}
                  </fieldset>
                </div>
              ))}
              {excludedTracks.length > 0 ? (
                <div className="space-y-2 border-t border-border pt-3">
                  <p className="case-meta">Excluded tracks</p>
                  <ul className="space-y-2">
                    {excludedTracks.map((track) => {
                      const angleKey = sourceById.get(track.source_id)?.key ?? "Unknown camera";
                      return (
                        <li key={track.id} className="flex items-center justify-between gap-2">
                          <span className="text-sm text-fg">
                            {angleKey} · {formatTimestamp(track.start_s)} · quality{" "}
                            {quality(track.quality)}
                          </span>
                          <Button
                            variant="secondary"
                            size="xs"
                            disabled={saving}
                            aria-label={`Re-include track at ${formatTimestamp(track.start_s)}`}
                            onClick={() => onExcludeTrack(track.id, false)}
                          >
                            Re-include track
                          </Button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ) : null}
            </div>
          </CardBody>
        </Card>

        {ownSuggestions.length > 0 ? (
          <Card variant="bordered" padding="none">
            <CardHeader
              title="Merge suggestions"
              description="Advisory only: merging groups the clusters, it assigns no person."
            />
            <CardBody>
              <ul className="space-y-3">
                {ownSuggestions.map((suggestion) => {
                  const otherKey =
                    suggestion.left_key === cluster.key
                      ? suggestion.right_key
                      : suggestion.left_key;
                  const otherLabel = faceClusterLabel(otherKey);
                  const avgCos = metric(suggestion.avg_cos);
                  const minCos = metric(suggestion.min_cos);
                  return (
                    <li
                      key={`${suggestion.left_key}-${suggestion.right_key}`}
                      className="flex items-start justify-between gap-3"
                    >
                      <div className="min-w-0 space-y-1">
                        <p className="text-sm font-medium text-fg">Merge with {otherLabel}</p>
                        {avgCos || minCos ? (
                          <p className="case-meta">
                            {avgCos ? `avg cosine ${avgCos}` : ""}
                            {avgCos && minCos ? " · " : ""}
                            {minCos ? `min cosine ${minCos}` : ""}
                          </p>
                        ) : null}
                        {suggestion.reasons.length > 0 ? (
                          <ul className="list-disc pl-4 text-xs text-fg-muted">
                            {suggestion.reasons.map((reason) => (
                              <li key={reason}>{reason}</li>
                            ))}
                          </ul>
                        ) : null}
                      </div>
                      <Button
                        variant="secondary"
                        size="sm"
                        className="shrink-0"
                        disabled={saving || mergingSuggestion !== null}
                        loading={mergingSuggestion === otherKey}
                        aria-label={`Merge ${label} with ${otherLabel}`}
                        onClick={() => void mergeSuggestion(suggestion)}
                      >
                        Merge
                      </Button>
                    </li>
                  );
                })}
              </ul>
            </CardBody>
          </Card>
        ) : null}
      </div>

      <FaceClusterMergeDialog
        open={mergeOpen}
        episodeId={episodeId}
        clusters={clusters}
        currentKey={cluster.key}
        onOpenChange={setMergeOpen}
        onMerged={(newKey) =>
          onGroupingChanged(newKey, `Face clusters merged into ${faceClusterLabel(newKey)}.`)
        }
      />
      <FaceClusterSplitDialog
        open={splitOpen}
        episodeId={episodeId}
        cluster={cluster}
        tracks={tracks}
        sources={sources}
        onOpenChange={setSplitOpen}
        onSplit={(newKey) =>
          onGroupingChanged(newKey, `Face cluster ${label} split into ${faceClusterLabel(newKey)}.`)
        }
      />
    </section>
  );
}
