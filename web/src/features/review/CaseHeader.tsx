import { useId } from 'react';
import { Download } from 'lucide-react';
import { Button, Meter } from '@ui';
import type { EpisodeDetail } from '../../api/types';
import type { Subject } from './types';

export interface CaseHeaderProps {
  episode: EpisodeDetail;
  showName: string;
  subjects: Subject[];
  clearedCount: number;
  faceCount: number;
  voiceCount: number;
  disabledReason: string | null;
  exporting: boolean;
  onExport: () => void;
}

/** Short, stable case number derived from the episode id. */
function caseNumber(episodeId: string): string {
  const compact = episodeId.replace(/[^0-9a-z]/gi, '').slice(0, 8).toUpperCase();
  return compact || 'UNFILED';
}

function filedDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'unknown';
  return date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
  });
}

/**
 * Case jacket header: the episode's file identity, clearance progress and
 * counters, plus the single export action. It owns no API calls; the page
 * decides when an export may start.
 */
export function CaseHeader({
  episode,
  showName,
  subjects,
  clearedCount,
  faceCount,
  voiceCount,
  disabledReason,
  exporting,
  onExport,
}: CaseHeaderProps) {
  const total = subjects.length;
  const allCleared = total > 0 && clearedCount >= total;
  const reasonId = useId();

  return (
    <header className="case-jacket">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="case-meta">
            {showName} · case file {caseNumber(episode.id)}
          </p>
          <h2 className="mt-1 truncate text-section-title text-fg">
            {episode.title || 'Untitled episode'}
          </h2>
          <p className="case-meta mt-1">
            Filed {filedDate(episode.created_at)} · updated {filedDate(episode.updated_at)}
          </p>
        </div>
        <div className="flex flex-col items-end gap-1">
          <Button
            variant="secondary"
            loading={exporting}
            disabled={disabledReason !== null}
            title={disabledReason ?? undefined}
            aria-describedby={disabledReason ? reasonId : undefined}
            onClick={onExport}
          >
            <Download size={16} /> Export labels
          </Button>
          {disabledReason ? (
            <p id={reasonId} className="max-w-64 text-right text-caption text-fg-muted">
              {disabledReason}
            </p>
          ) : null}
        </div>
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Meter
          label="Clearance"
          value={clearedCount}
          max={total || 1}
          showValue
          tone={allCleared ? 'success' : 'warning'}
        />
        <dl className="grid grid-cols-3 gap-2">
          <div className="case-stat">
            <dt className="case-meta">Cleared</dt>
            <dd className="case-stat-value">{clearedCount}</dd>
          </div>
          <div className="case-stat">
            <dt className="case-meta">Faces</dt>
            <dd className="case-stat-value">{faceCount}</dd>
          </div>
          <div className="case-stat">
            <dt className="case-meta">Voices</dt>
            <dd className="case-stat-value">{voiceCount}</dd>
          </div>
        </dl>
      </div>
    </header>
  );
}
