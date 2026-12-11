import { useState } from 'react';
import { Activity, Mic, ScanFace, Sparkles, Volume2 } from 'lucide-react';
import type { AnalysisJobKind } from '../../api/client';
import type { Job } from '../../api/types';
import { Button, Card, CardBody, CardHeader, cn } from '@ui';

const KINDS: {
  kind: AnalysisJobKind;
  label: string;
  description: string;
  icon: typeof ScanFace;
}[] = [
  {
    kind: 'analyze_episode',
    label: 'Analyze episode',
    description:
      'Faces, speaker turns and voiceprints in one pass. Review the lineup when it finishes.',
    icon: Sparkles,
  },
  {
    kind: 'detect_faces',
    label: 'Detect faces',
    description: 'Sample the angles, cluster faces and write thumbnails on CPU.',
    icon: ScanFace,
  },
  {
    kind: 'diarize_episode',
    label: 'Diarize',
    description: 'Speaker turns from per-mic VAD or the diarizer.',
    icon: Mic,
  },
  {
    kind: 'embed_voices',
    label: 'Embed voices',
    description: 'Write per-cluster voiceprints (analysis/voiceprints.json in the bucket).',
    icon: Volume2,
  },
  {
    kind: 'detect_asd',
    label: 'Active speaker',
    description: 'Score face tracks with the configured Light-ASD artifact.',
    icon: Activity,
  },
];

export interface AnalysisPanelProps {
  jobs: Job[];
  onEnqueue: (kind: AnalysisJobKind) => Promise<unknown>;
}

export function AnalysisPanel({ jobs, onEnqueue }: AnalysisPanelProps) {
  const [busy, setBusy] = useState<AnalysisJobKind | null>(null);
  const [error, setError] = useState<string | null>(null);

  const latest = new Map<string, Job>();
  for (const job of jobs) {
    if (!latest.has(job.kind)) latest.set(job.kind, job);
  }

  const run = async (kind: AnalysisJobKind) => {
    setBusy(kind);
    setError(null);
    try {
      await onEnqueue(kind);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not enqueue the job.');
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title="Analysis"
        description="Jobs run on the queue; this panel polls progress and reloads the lanes when they finish."
      />
      <CardBody>
        <div className="grid gap-3 md:grid-cols-2">
          {KINDS.map((entry) => {
            const job = latest.get(entry.kind);
            const running = job?.status === 'queued' || job?.status === 'running';
            const Icon = entry.icon;
            return (
              <div
                key={entry.kind}
                className="rounded-lg border border-border bg-bg-inset p-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex min-w-0 gap-2">
                    <Icon className="mt-0.5 shrink-0 text-fg-muted" size={16} />
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-fg">{entry.label}</p>
                      <p className="text-xs text-fg-muted">{entry.description}</p>
                    </div>
                  </div>
                  <Button
                    size="sm"
                    variant="secondary"
                    loading={busy === entry.kind}
                    disabled={running || busy !== null}
                    onClick={() => void run(entry.kind)}
                  >
                    Run
                  </Button>
                </div>
                {job ? (
                  <div className="mt-3 space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-fg-muted">
                      <span className={statusClass(job.status)}>{job.status}</span>
                      <span>{Math.round(job.progress * 100)}%</span>
                    </div>
                    <div className="h-1.5 overflow-hidden rounded-full bg-bg-muted">
                      <div
                        className={cn(
                          'h-full rounded-full transition-[width]',
                          job.status === 'failed' ? 'bg-danger-500' : 'bg-accent-500',
                        )}
                        style={{ width: `${Math.max(0, Math.min(100, job.progress * 100))}%` }}
                      />
                    </div>
                    {job.message ? (
                      <p className="truncate text-[11px] text-fg-subtle">{job.message}</p>
                    ) : null}
                  </div>
                ) : (
                  <p className="mt-3 text-[11px] text-fg-subtle">Never run.</p>
                )}
              </div>
            );
          })}
        </div>
        {error ? (
          <p role="alert" className="mt-3 text-sm text-danger-700">
            {error}
          </p>
        ) : null}
      </CardBody>
    </Card>
  );
}

function statusClass(status: Job['status']): string {
  if (status === 'failed') return 'font-medium text-danger-700';
  if (status === 'succeeded') return 'font-medium text-success-700';
  if (status === 'running') return 'font-medium text-accent-700';
  return 'text-fg-muted';
}
