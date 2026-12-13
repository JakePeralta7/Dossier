import { Badge } from "@ui";
import { useEffect, useState } from "react";
import { api } from "../../api/client";
import type { SpeakerAudit } from "../../api/types";

function seconds(value: number): string {
  return Math.round(value).toLocaleString();
}

function reasonBadge(row: SpeakerAudit) {
  if (row.reason === "lost") return <Badge variant="danger">Lost</Badge>;
  if (row.reason === "low_activity") return <Badge variant="warning">Low activity</Badge>;
  if (row.reason === "no_speech") return <Badge variant="neutral">No speech</Badge>;
  return null;
}

/**
 * Per-person expected (mic truth) vs detected (materialised turns)
 * speech seconds for the episode, with a flag when a speaker looks
 * lost or low-activity. Read-only: rows refresh when confirmations
 * change attribution or a new diarization lands.
 */
export function SpeakerAuditSection({
  episodeId,
  refreshKey = 0,
}: {
  episodeId: string;
  /** Bump after an in-session confirmation to refetch attribution. */
  refreshKey?: number;
}) {
  const [rows, setRows] = useState<SpeakerAudit[]>([]);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setRows([]);
    setFailed(false);
    api
      .listSpeakerAudit(episodeId)
      .then((page) => {
        if (!cancelled) setRows(page.items);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [episodeId, refreshKey]);

  return (
    <section aria-label="Speaker audit" className="rounded-sm border border-border bg-bg-muted p-3">
      <p className="case-meta">Speaker audit</p>
      <p className="mt-1 text-xs text-fg-muted">
        Expected speech from mic truth vs detected in matched turns.
      </p>
      {failed ? (
        <p className="mt-2 text-sm text-fg-muted">Speaker audit unavailable</p>
      ) : rows.length === 0 ? (
        <p className="mt-2 text-sm text-fg-muted">No speaker audit rows yet</p>
      ) : (
        <ul className="mt-2 space-y-2">
          {rows.map((row) => (
            <li key={row.person_id} className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-sm text-fg">{row.person_name}</p>
                <p className="case-meta">
                  {seconds(row.expected_speech_s)} s expected · {seconds(row.detected_speech_s)} s
                  detected
                </p>
              </div>
              <div className="flex shrink-0 flex-wrap items-center justify-end gap-1">
                {reasonBadge(row)}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
