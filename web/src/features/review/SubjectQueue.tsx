import { useEffect, useRef, useState } from 'react';
import { User } from 'lucide-react';
import { Badge, type BadgeVariant } from '@ui';
import { api } from '../../api/client';
import { formatDuration } from '../../api/format';
import { clearedSubject } from './review';
import type { Subject } from './types';

export interface SubjectQueueProps {
  subjects: Subject[];
  selectedCluster: string | null;
  onSelect: (cluster: string) => void;
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toLowerCase();
  return tag === 'input' || tag === 'textarea' || tag === 'select' || target.isContentEditable;
}

/** Persisted file status; draft edits belong to the sheet, not the queue. */
function statusFor(subject: Subject): { label: string; variant: BadgeVariant } {
  if (clearedSubject(subject)) return { label: 'Cleared', variant: 'success' };
  if (subject.personId) return { label: 'Identified', variant: 'warning' };
  return { label: 'Unreviewed', variant: 'neutral' };
}

function FaceThumb({ trackId, label }: { trackId: string; label: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return (
      <span className="case-silhouette flex h-full w-full items-center justify-center">
        <User size={22} aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={api.faceThumbUrl(trackId)}
      alt={`Face exhibit for ${label}`}
      className="h-full w-full object-cover"
      onError={() => setFailed(true)}
    />
  );
}

/**
 * The subject rail. One row per diarization cluster; clicking selects and
 * `j`/`k` or the arrow keys move the selection when focus is not in an
 * editable control. A single responsive rail serves both the desktop column
 * and the mobile horizontal strip, so the shortcut is never bound twice.
 */
export function SubjectQueue({ subjects, selectedCluster, onSelect }: SubjectQueueProps) {
  const itemRefs = useRef(new Map<string, HTMLButtonElement>());

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (isEditableTarget(event.target)) return;
      // A modal owns the keyboard: never move the selection behind it (the
      // merge dialog reads the selected subject as its source).
      if (
        event.target instanceof Element &&
        event.target.closest('[role="dialog"], [role="alertdialog"]')
      ) {
        return;
      }

      const key = event.key.toLowerCase();
      const step =
        key === 'j' || key === 'arrowdown' || key === 'arrowright'
          ? 1
          : key === 'k' || key === 'arrowup' || key === 'arrowleft'
            ? -1
            : 0;
      if (step === 0 || subjects.length === 0) return;

      event.preventDefault();
      const current = subjects.findIndex((subject) => subject.cluster === selectedCluster);
      const nextIndex =
        current === -1
          ? step > 0
            ? 0
            : subjects.length - 1
          : (current + step + subjects.length) % subjects.length;
      const next = subjects[nextIndex];
      const hadFocus = itemRefs.current.get(selectedCluster ?? '') === document.activeElement;

      onSelect(next.cluster);

      const node = itemRefs.current.get(next.cluster);
      if (!node) return;
      if (hadFocus) node.focus();
      else node.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [subjects, selectedCluster, onSelect]);

  return (
    <div
      role="listbox"
      aria-label="Subject queue"
      className="flex gap-2 overflow-x-auto pb-2 lg:flex-col lg:overflow-x-visible lg:pb-0"
    >
      {subjects.map((subject) => {
        const selected = subject.cluster === selectedCluster;
        const status = statusFor(subject);
        return (
          <button
            key={subject.cluster}
            ref={(node) => {
              if (node) itemRefs.current.set(subject.cluster, node);
              else itemRefs.current.delete(subject.cluster);
            }}
            type="button"
            role="option"
            aria-selected={selected}
            tabIndex={selected ? 0 : -1}
            onClick={() => onSelect(subject.cluster)}
            className="case-queue-item flex min-w-60 shrink-0 items-center gap-3 p-2 text-left lg:w-full lg:min-w-0"
          >
            <span className="flex h-14 w-14 shrink-0 items-center justify-center overflow-hidden rounded-sm border border-border bg-bg-muted">
              {subject.faceTrackId ? (
                <FaceThumb
                  key={subject.faceTrackId}
                  trackId={subject.faceTrackId}
                  label={subject.code}
                />
              ) : (
                <span className="case-silhouette flex h-full w-full items-center justify-center">
                  <User size={22} aria-hidden="true" />
                </span>
              )}
            </span>
            <span className="min-w-0 flex-1">
              <span className="case-meta block">{subject.code}</span>
              <span className="block truncate text-sm font-medium text-fg">
                {subject.personName ?? (
                  <>
                    <span className="sr-only">Unidentified</span>
                    <span className="case-redaction" aria-hidden="true" />
                  </>
                )}
              </span>
              <span className="mt-1 flex flex-wrap items-center gap-2">
                <Badge variant={status.variant}>{status.label}</Badge>
                <span className="case-meta">{formatDuration(subject.durationS)}</span>
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
