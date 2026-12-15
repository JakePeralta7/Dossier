import { Badge, Button, Spinner } from "@ui";
import { ScanFace } from "lucide-react";
import { useState } from "react";
import { api } from "../../api/client";
import type { FaceCluster, SeedProposal } from "../../api/types";
import { useDelayedLoading } from "../../components/useDelayedLoading";
import {
  faceAssignmentMethodLabel,
  faceClusterLabel,
  faceClusterStatus,
  matchStrengthLabel,
} from "./review";

export interface FaceClusterQueueProps {
  clusters: FaceCluster[];
  selectedKey: string | null;
  onSelect: (key: string) => void;
  /** The face-cluster read failed; the subject queue still works. */
  unavailable?: boolean;
  seedProposals?: SeedProposal[] | null;
  autoAssigning?: boolean;
  onAutoAssign?: () => void;
  onEnrolSeed?: (personId: string, clusterKey: string) => void;
  /** Clusters are still fetching: delayed spinner, never the empty line. */
  loading?: boolean;
}

function RepThumb({ trackId, label }: { trackId: string; label: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className="flex h-full w-full items-center justify-center bg-bg-muted text-fg-subtle">
        <ScanFace size={22} aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={api.faceThumbUrl(trackId)}
      alt={`Representative face for ${label}`}
      className="h-full w-full object-cover"
      onError={() => setFailed(true)}
    />
  );
}

function countLabel(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

/**
 * The face-cluster rail, below the subject queue. One row per cross-camera
 * face identity cluster; selecting a row replaces the subject sheet with the
 * face-cluster sheet.
 */
export function FaceClusterQueue({
  clusters,
  selectedKey,
  onSelect,
  unavailable = false,
  seedProposals = null,
  autoAssigning = false,
  onAutoAssign,
  onEnrolSeed,
  loading = false,
}: FaceClusterQueueProps) {
  const showSpinner = useDelayedLoading(loading);
  return (
    <div aria-busy={loading || undefined} className="space-y-2">
      <h3 className="text-sm font-medium text-fg">Face clusters</h3>
      {unavailable ? (
        <>
          <p className="case-meta">Face clusters unavailable</p>
          <p className="text-sm text-fg-muted">
            Voice review still works. Reload the page to retry face clusters.
          </p>
        </>
      ) : loading ? (
        showSpinner ? (
          <p
            role="status"
            aria-busy="true"
            className="flex items-center gap-2 text-sm text-fg-muted"
          >
            <Spinner /> Loading face clusters…
          </p>
        ) : null
      ) : clusters.length === 0 ? (
        <>
          <p className="case-meta">No face clusters yet.</p>
          <p className="text-sm text-fg-muted">
            Face clusters appear after face detection runs on the episode.
          </p>
        </>
      ) : (
        <div
          role="listbox"
          aria-label="Face cluster queue"
          className="flex gap-2 overflow-x-auto rounded-sm pb-2 lg:flex-col lg:overflow-x-visible lg:pb-0"
        >
          {clusters.map((cluster) => {
            const selected = cluster.key === selectedKey;
            const status = faceClusterStatus(cluster);
            const label = faceClusterLabel(cluster.key);
            const methodLabel = faceAssignmentMethodLabel(cluster.assignment_method);
            const strength =
              cluster.auto_score != null
                ? matchStrengthLabel(cluster.auto_score, cluster.auto_margin)
                : null;
            const strengthText = [methodLabel, strength].filter(Boolean).join(" · ");
            return (
              <button
                key={cluster.key}
                type="button"
                role="option"
                aria-selected={selected}
                onClick={() => onSelect(cluster.key)}
                className="case-queue-item focus-ring flex min-w-60 shrink-0 items-center gap-3 p-2 text-left lg:w-full lg:min-w-0"
              >
                <span className="flex h-14 w-14 shrink-0 items-center justify-center overflow-hidden rounded-sm border border-border bg-bg-muted">
                  <RepThumb trackId={cluster.representative_track_id} label={label} />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="case-meta block">{label}</span>
                  <span className="block truncate text-sm font-medium text-fg">
                    {cluster.person_name ?? "Unidentified"}
                  </span>
                  <span className="mt-1 flex flex-wrap items-center gap-2">
                    <Badge variant={status.variant}>{status.label}</Badge>
                    <span className="case-meta">
                      {countLabel(cluster.track_ids.length, "track", "tracks")} ·{" "}
                      {countLabel(cluster.source_keys.length, "camera", "cameras")}
                    </span>
                  </span>
                  {strengthText ? (
                    <span className="mt-1 block text-xs text-fg-muted">{strengthText}</span>
                  ) : null}
                </span>
              </button>
            );
          })}
        </div>
      )}
      {onAutoAssign ? (
        <div>
          <Button
            variant="secondary"
            size="sm"
            onClick={onAutoAssign}
            loading={autoAssigning}
            disabled={autoAssigning}
          >
            Auto-assign faces
          </Button>
          <p className="case-meta mt-1">
            Fits the bar on confirmed clusters, then suggests assignments at the fitted thresholds
            (applying them automatically is off until precision is proven); suggestions stay in the
            queue below with their scores in the sheet.
          </p>
        </div>
      ) : null}
      {seedProposals && onEnrolSeed ? (
        <div className="space-y-1">
          <h4 className="text-xs font-medium text-fg">Seed proposals</h4>
          {seedProposals.map((proposal) => {
            const top = proposal.candidates[0];
            if (!top) return null;
            return (
              <div key={proposal.person_id} className="flex items-center justify-between gap-2">
                <span className="case-meta">
                  {proposal.person_name}: {faceClusterLabel(top.cluster_key)}
                  {top.mic_lift != null ? ` · mic lift ${top.mic_lift.toFixed(3)}` : ""}
                </span>
                <Button
                  variant="ghost"
                  size="xs"
                  disabled={autoAssigning}
                  onClick={() => onEnrolSeed(proposal.person_id, top.cluster_key)}
                >
                  Enrol
                </Button>
              </div>
            );
          })}
        </div>
      ) : null}{" "}
    </div>
  );
}
