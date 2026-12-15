import { Badge, Spinner, Switch } from "@ui";
import { User } from "lucide-react";
import { type KeyboardEvent, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { formatDuration } from "../../api/format";
import { useDelayedLoading } from "../../components/useDelayedLoading";
import { draftStatusFor, matchMethodLabel, matchStrengthLabel, subjectMicLabel } from "./review";
import { persistShortcuts, readShortcutsEnabled } from "./shortcuts";
import type { Subject } from "./types";

export interface SubjectQueueProps {
  subjects: Subject[];
  selectedCluster: string | null;
  onSelect: (cluster: string) => void;
  /** Subjects are still fetching: delayed spinner instead of an empty rail. */
  loading?: boolean;
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.closest("[contenteditable]")) return true;
  const tag = target.tagName.toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select";
}

/**
 * True when focus is in - or the document has open - a dialog, combobox or
 * listbox popup that owns the keyboard. The queue's own listbox is exempt.
 */
function isBlockedTarget(target: EventTarget | null, queue: HTMLElement | null): boolean {
  if (target instanceof Element) {
    if (target.closest('[role="dialog"], [role="alertdialog"]')) return true;
    if (
      target.closest(
        '[role="combobox"], [aria-expanded="true"], [data-radix-popper-content-wrapper]',
      )
    ) {
      return true;
    }
    const listbox = target.closest('[role="listbox"]');
    if (listbox && !(queue?.contains(listbox) ?? false)) return true;
  }
  // Portals render outside the focused subtree, so also check the document.
  if (
    document.querySelector(
      '[role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"]',
    )
  ) {
    return true;
  }
  if (document.querySelector('[role="combobox"][aria-expanded="true"]')) return true;
  if (document.querySelector("[data-radix-popper-content-wrapper]")) return true;
  return Array.from(document.querySelectorAll('[role="listbox"]')).some((node) => node !== queue);
}

/** Persisted file status; draft edits belong to the sheet, not the queue. */
function statusFor(subject: Subject) {
  return draftStatusFor(subject, subject.personId ?? "", false);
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
 * `j`/`k` or the arrow keys move the selection while the queue itself is
 * focused. The character shortcuts can be turned off (persisted in
 * `dossier.review.shortcuts`); with them off the arrow keys still navigate and
 * every card is a normal tab stop.
 * A single responsive rail serves both the desktop column and the mobile
 * horizontal strip, so the shortcut is never bound twice.
 */
export function SubjectQueue({
  subjects,
  selectedCluster,
  onSelect,
  loading = false,
}: SubjectQueueProps) {
  const showSpinner = useDelayedLoading(loading);
  const itemRefs = useRef(new Map<string, HTMLButtonElement>());
  const queueRef = useRef<HTMLDivElement>(null);
  const [enabled, setEnabled] = useState(readShortcutsEnabled);
  const idPrefix = useId();
  const hintId = `${idPrefix}-hint`;
  const switchId = `${idPrefix}-shortcuts`;
  const optionId = (index: number) => `${idPrefix}-option-${index}`;
  const selectedIndex = subjects.findIndex((subject) => subject.cluster === selectedCluster);

  const setShortcuts = (next: boolean) => {
    setEnabled(next);
    persistShortcuts(next);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.defaultPrevented) return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (isEditableTarget(event.target)) return;
    if (isBlockedTarget(event.target, queueRef.current)) return;

    const key = event.key.toLowerCase();
    // WCAG 2.1.4 covers character shortcuts only: the toggle silences `j`/`k`,
    // while the arrow keys keep moving a focused listbox.
    if (!enabled && (key === "j" || key === "k")) return;
    const step =
      key === "j" || key === "arrowdown" || key === "arrowright"
        ? 1
        : key === "k" || key === "arrowup" || key === "arrowleft"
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
    const hadFocus = queueRef.current?.contains(document.activeElement) ?? false;

    onSelect(next.cluster);

    if (hadFocus) queueRef.current?.focus({ preventScroll: true });
    itemRefs.current.get(next.cluster)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  };

  return (
    <div aria-busy={loading || undefined} className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p id={hintId} className="case-meta">
          {enabled
            ? "J/K or arrow keys move the queue while it is focused."
            : "J/K off; arrow keys still move the queue. Tab to a card and press Enter."}
        </p>
        <span className="flex items-center gap-2">
          <label htmlFor={switchId} className="case-meta">
            Keyboard shortcuts
          </label>
          <Switch
            id={switchId}
            checked={enabled}
            onCheckedChange={setShortcuts}
            aria-label="Keyboard shortcuts"
            aria-describedby={hintId}
          />
        </span>
      </div>

      {loading ? (
        showSpinner ? (
          <p
            role="status"
            aria-busy="true"
            className="flex items-center gap-2 text-sm text-fg-muted"
          >
            <Spinner /> Loading subjects…
          </p>
        ) : null
      ) : subjects.length === 0 ? (
        <p className="text-sm text-fg-muted">
          No subjects yet. Run analysis on the episode, then reload this page to review them.
        </p>
      ) : (
        <div
          ref={queueRef}
          role="listbox"
          aria-label="Subject queue"
          aria-activedescendant={selectedIndex >= 0 ? optionId(selectedIndex) : undefined}
          tabIndex={0}
          onKeyDown={handleKeyDown}
          className="focus-ring flex gap-2 overflow-x-auto rounded-sm pb-2 lg:flex-col lg:overflow-x-visible lg:pb-0"
        >
          {subjects.map((subject, index) => {
            const selected = subject.cluster === selectedCluster;
            const status = statusFor(subject);
            const micLabel = subjectMicLabel(subject);
            const strength = matchStrengthLabel(subject.score, subject.margin);
            const methodLabel = matchMethodLabel(subject.method);
            const strengthText = [strength, methodLabel].filter(Boolean).join(" · ");
            return (
              <button
                key={subject.cluster}
                id={optionId(index)}
                ref={(node) => {
                  if (node) itemRefs.current.set(subject.cluster, node);
                  else itemRefs.current.delete(subject.cluster);
                }}
                type="button"
                role="option"
                aria-selected={selected}
                tabIndex={enabled ? -1 : 0}
                onClick={() => onSelect(subject.cluster)}
                className="case-queue-item focus-ring flex min-w-60 shrink-0 items-center gap-3 p-2 text-left lg:w-full lg:min-w-0"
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
                    {micLabel ?? subject.personName ?? (
                      <>
                        <span className="sr-only">Unidentified</span>
                        <span className="case-redaction" aria-hidden="true" />
                      </>
                    )}
                  </span>
                  {micLabel && subject.personName ? (
                    <span className="block truncate text-xs text-fg-muted">
                      {subject.personName}
                    </span>
                  ) : null}
                  <span className="mt-1 flex flex-wrap items-center gap-2">
                    {micLabel ? <Badge variant="info">Dedicated mic</Badge> : null}
                    <Badge variant={status.variant}>{status.label}</Badge>
                    <span className="case-meta">{formatDuration(subject.durationS)}</span>
                  </span>
                  {strengthText ? (
                    <span className="mt-1 block text-xs text-fg-muted">
                      {strengthText} · score {subject.score.toFixed(3)}
                    </span>
                  ) : null}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
