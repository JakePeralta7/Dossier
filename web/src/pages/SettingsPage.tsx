import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  ConfirmDialog,
  ErrorSummary,
  type ErrorSummaryItem,
  Field,
  FormField,
  fieldErrorsToSummaryItems,
  Input,
  Loading,
  PageLayout,
  Select,
  SettingsGroup,
  SettingsNavSelect,
  SettingsSaveBar,
} from "@ui";
import { Cog } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { ApiError, errorText } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type {
  OperatorSettings,
  SettingField,
  SettingsS3TestInput,
  SettingsView,
  SetupStatus,
} from "../api/types";
import { ApiTokensCard } from "../components/ApiTokensCard";
import { S3ConnectionForm } from "../components/S3ConnectionForm";
import { ModelArtifacts } from "./ModelArtifacts";
import { settingInputId } from "./settingsShared";

type DraftValue = string | boolean;

interface SecretDraft {
  action: "keep" | "replace" | "clear";
  value: string;
}

const KEEP_SECRET: SecretDraft = { action: "keep", value: "" };

/** A departure held until the unsaved-changes dialog is answered. */
type PendingLeave = { kind: "back" } | { kind: "link"; to: string };

/** True when the OS asks for calm: hash jumps scroll instantly, not smoothly. */
function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/**
 * Browser paths include the router basename (`import.meta.env.BASE_URL`, the
 * same value main.tsx passes to BrowserRouter); `navigate()` prepends it again,
 * so strip it before handing an anchor target to the router.
 */
function appRelativePath(pathname: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  if (!base) return pathname;
  if (pathname === base) return "/";
  if (!pathname.startsWith(`${base}/`)) return pathname;
  return pathname.slice(base.length);
}

type SettingGroup = SettingsView["sections"][number]["groups"][number];

interface GroupCounts {
  unsaved: number;
  errors: number;
  restartPending: number;
  configuredSecrets: number;
  totalSecrets: number;
  customised: number;
}

function isSecretDirty(secret: SecretDraft): boolean {
  return secret.action === "clear" || (secret.action === "replace" && secret.value.trim() !== "");
}

function groupCounts(
  view: SettingsView,
  group: SettingGroup,
  draft: Record<string, DraftValue>,
  secrets: Record<string, SecretDraft>,
  fieldErrors: FieldErrors,
  restartNotice: string[],
): GroupCounts {
  const counts: GroupCounts = {
    unsaved: 0,
    errors: 0,
    restartPending: 0,
    configuredSecrets: 0,
    totalSecrets: 0,
    customised: 0,
  };
  const groupKeys = new Set(group.fields.map((field) => field.key));
  const restartKeys = new Set(restartNotice.filter((key) => groupKeys.has(key)));
  for (const field of group.fields as SettingField[]) {
    if (fieldErrors[field.key]) counts.errors += 1;
    if (field.secret) {
      counts.totalSecrets += 1;
      if (isSecretConfigured(view, field)) counts.configuredSecrets += 1;
      if (isSecretDirty(secrets[field.key] ?? KEEP_SECRET)) counts.unsaved += 1;
      continue;
    }
    if (draft[field.key] !== toDraft(field, view.values[field.key])) {
      counts.unsaved += 1;
      if (field.restart_required) restartKeys.add(field.key);
    }
    if (field.default !== undefined && draft[field.key] !== toDraft(field, field.default)) {
      counts.customised += 1;
    }
  }
  counts.restartPending = restartKeys.size;
  return counts;
}

function conditionActive(
  group: SettingGroup,
  draft: Record<string, DraftValue>,
  view: SettingsView,
): boolean {
  if (!group.visible_when) return true;
  return Object.entries(group.visible_when).every(([key, expected]) => {
    const current = key in draft ? draft[key] : view.values[key];
    return String(current ?? "") === expected;
  });
}

function conditionNote(group: SettingGroup, fields: Map<string, SettingField>): string | null {
  if (!group.visible_when) return null;
  const parts = Object.entries(group.visible_when).map(([key, expected]) => {
    const label = fields.get(key)?.label ?? key;
    const value = expected === "true" ? "on" : expected === "false" ? "off" : expected;
    return `${label} is ${value}`;
  });
  return `Used when ${parts.join(" and ")}.`;
}

interface ExpansionInput {
  group: SettingGroup;
  manual: boolean | undefined;
  hashTarget: string | null;
  condition: boolean;
  counts: GroupCounts;
}

// Manual-first, matching the shared SettingsGroup policy: an explicit
// choice wins; otherwise problems and deep links auto-open, an inactive
// condition collapses, and advanced groups start closed.
function shouldExpandGroup({
  group,
  manual,
  hashTarget,
  condition,
  counts,
}: ExpansionInput): boolean {
  if (manual !== undefined) return manual;
  if (hashTarget === group.anchor) return true;
  if (counts.unsaved > 0 || counts.errors > 0 || counts.restartPending > 0) return true;
  if (group.visible_when) return condition;
  if (counts.totalSecrets > 0 && counts.configuredSecrets < counts.totalSecrets) return true;
  return !group.advanced;
}

// A deep link may target a section, a group or a field control.
function groupAnchorForHash(hash: string, view: SettingsView): string | null {
  if (!hash) return null;
  for (const section of view.sections) {
    if (section.anchor === hash) return section.groups[0]?.anchor ?? null;
    for (const group of section.groups) {
      if (group.anchor === hash) return group.anchor;
      if (group.fields.some((field) => settingInputId(field.key) === hash)) return group.anchor;
    }
  }
  return null;
}

function GroupSummary({ counts }: { counts: GroupCounts }) {
  const parts: string[] = [];
  if (counts.totalSecrets > 0) {
    parts.push(
      `${counts.configuredSecrets} of ${counts.totalSecrets} secret${counts.totalSecrets === 1 ? "" : "s"} configured`,
    );
  }
  if (counts.customised > 0) parts.push(`${counts.customised} customised`);
  if (counts.unsaved > 0) parts.push(`${counts.unsaved} unsaved`);
  if (counts.restartPending > 0) parts.push(`${counts.restartPending} restart pending`);
  if (counts.errors > 0) parts.push(`${counts.errors} error${counts.errors === 1 ? "" : "s"}`);
  if (parts.length === 0) return null;
  return <p className="text-xs text-fg-muted">{parts.join(" · ")}</p>;
}

function errorSummaryItems(
  errors: FieldErrors,
  order: string[],
  formMessages: string[] = [],
): ErrorSummaryItem[] {
  const fieldIdByName: Record<string, string> = {};
  for (const key of Object.keys(errors)) fieldIdByName[key] = settingInputId(key);
  return [
    ...fieldErrorsToSummaryItems(errors, { order, fieldIdByName }),
    ...formMessages.map((message) => ({ message })),
  ];
}

function allFields(view: SettingsView): SettingField[] {
  return view.sections.flatMap((section) =>
    section.groups.flatMap((group) => group.fields as SettingField[]),
  );
}

function fieldIndex(view: SettingsView): Map<string, SettingField> {
  return new Map(allFields(view).map((field) => [field.key, field]));
}

function toDraft(field: SettingField, value: unknown): DraftValue {
  if (field.type === "bool") return Boolean(value);
  if (field.type === "list") {
    return Array.isArray(value) ? value.join(", ") : value == null ? "" : String(value);
  }
  if (value === null || value === undefined) return "";
  return String(value);
}

function fromDraft(field: SettingField, value: DraftValue): unknown {
  if (field.type === "bool") return Boolean(value);
  const text = typeof value === "string" ? value : String(value);
  if (field.type === "number") {
    const trimmed = text.trim();
    return trimmed === "" ? null : Number(trimmed);
  }
  if (field.type === "list") {
    return text
      .split(",")
      .map((part) => part.trim())
      .filter(Boolean);
  }
  if (field.type === "path") {
    const trimmed = text.trim();
    return trimmed === "" ? null : trimmed;
  }
  return text;
}

function buildDraft(view: SettingsView): Record<string, DraftValue> {
  const draft: Record<string, DraftValue> = {};
  for (const field of allFields(view)) {
    if (field.secret) continue;
    draft[field.key] = toDraft(field, view.values[field.key]);
  }
  return draft;
}

function buildSecrets(view: SettingsView): Record<string, SecretDraft> {
  const secrets: Record<string, SecretDraft> = {};
  for (const field of allFields(view)) {
    if (field.secret) secrets[field.key] = KEEP_SECRET;
  }
  return secrets;
}

function isSecretConfigured(view: SettingsView, field: SettingField): boolean {
  if (field.configured != null) return field.configured;
  return Boolean(view.values[`${field.key}_configured`]);
}

function isDirty(
  view: SettingsView,
  draft: Record<string, DraftValue>,
  secrets: Record<string, SecretDraft>,
): boolean {
  for (const field of allFields(view)) {
    if (field.secret) {
      const secret = secrets[field.key] ?? KEEP_SECRET;
      if (secret.action === "clear") return true;
      if (secret.action === "replace" && secret.value.trim()) return true;
      continue;
    }
    if (draft[field.key] !== toDraft(field, view.values[field.key])) return true;
  }
  return false;
}

function boundsHint(field: SettingField): string {
  if (field.type !== "number") return "";
  const parts: string[] = [];
  if (field.min != null) parts.push(`min ${field.min}`);
  if (field.max != null) parts.push(`max ${field.max}`);
  // The metadata min may be inclusive even when the validator is exclusive
  // (gt): never advertise the boundary as valid, always let the server decide.
  return parts.length ? ` Server-enforced bounds: ${parts.join(", ")}.` : "";
}

function statusCode(err: unknown): number | null {
  return err instanceof ApiError ? err.status : null;
}

// ----------------------------------------------------------------- fields

interface ControlProps {
  field: SettingField;
  value: DraftValue;
  error?: string | undefined;
  configured: boolean;
  storedError?: string | undefined;
  secret: SecretDraft;
  onChange: (value: DraftValue) => void;
  onSecretChange: (value: SecretDraft) => void;
}

function RestartBadge({ field }: { field: SettingField }) {
  if (!field.restart_required) return null;
  const processList = field.restart_processes ?? [];
  const processes = processList.length ? processList.join(", ") : "the affected process";
  return (
    <p className="mt-1">
      <Badge variant="warning">Restart required: {processes}</Badge>
    </p>
  );
}

function SecretControl({
  field,
  error,
  configured,
  storedError,
  secret,
  onSecretChange,
}: ControlProps) {
  const id = settingInputId(field.key);
  const status =
    secret.action === "clear"
      ? "Will be cleared"
      : secret.action === "replace" && secret.value.trim()
        ? "Will be replaced"
        : configured
          ? "Configured"
          : "Not set";
  const placeholder = configured
    ? "Leave blank to keep the stored value"
    : "Enter a value to store it";
  return (
    <div className="space-y-1.5">
      <Field
        id={id}
        label={field.label}
        hint={
          <>
            <Badge variant={configured ? "success" : "neutral"}>{status}</Badge> {field.description}{" "}
            The stored value is never shown. Leave blank to keep it, type a new value to replace it,
            or clear it explicitly.
          </>
        }
        error={error}
      >
        <div className="flex min-w-0 flex-wrap items-start gap-2">
          <Input
            type="password"
            value={secret.value}
            placeholder={placeholder}
            autoComplete="new-password"
            disabled={secret.action === "clear"}
            onChange={(event) => {
              const next = event.target.value;
              onSecretChange({ action: next ? "replace" : "keep", value: next });
            }}
            className="min-w-0 flex-1"
          />
          {secret.action === "clear" ? (
            <Button type="button" variant="secondary" onClick={() => onSecretChange(KEEP_SECRET)}>
              Undo clear
            </Button>
          ) : configured ? (
            <Button
              type="button"
              variant="secondary"
              onClick={() => onSecretChange({ action: "clear", value: "" })}
            >
              Clear
            </Button>
          ) : null}
        </div>
      </Field>
      {storedError ? (
        <p className="text-xs text-danger-700" role="alert">
          The stored value cannot be decrypted ({storedError}). Check the settings encryption key,
          then replace or clear it.
        </p>
      ) : null}
    </div>
  );
}

function Control(props: ControlProps) {
  const { field, value, error, onChange } = props;
  const id = settingInputId(field.key);
  if (field.secret) {
    return <SecretControl {...props} />;
  }
  if (field.type === "bool") {
    return (
      <div>
        <CheckboxField
          id={id}
          label={field.label}
          checked={Boolean(value)}
          onChange={(checked) => onChange(checked)}
          hint={field.description}
        />
        {error ? (
          <p id={`${id}-error`} role="alert" className="mt-1 text-xs text-danger-700">
            {error}
          </p>
        ) : null}
        <RestartBadge field={field} />
      </div>
    );
  }
  if (field.type === "enum") {
    return (
      <div>
        <Field id={id} label={field.label} hint={field.description} error={error}>
          <Select value={String(value)} onChange={(event) => onChange(event.target.value)}>
            {(field.options ?? []).map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </Select>
        </Field>
        <RestartBadge field={field} />
      </div>
    );
  }
  const hint = `${field.description}${boundsHint(field)}${
    field.type === "list" ? " Comma-separated values." : ""
  }`;
  return (
    <div>
      <FormField
        id={id}
        label={field.label}
        value={typeof value === "string" ? value : String(value)}
        onChange={onChange}
        type={field.type === "number" ? "number" : "text"}
        step={field.type === "number" ? "any" : undefined}
        hint={hint}
        error={error}
      />
      <RestartBadge field={field} />
    </div>
  );
}

// ------------------------------------------------------- read-only facts

function FactTable({ rows }: { rows: Array<{ label: string; value: string }> }) {
  return (
    <dl className="divide-y divide-border">
      {rows.map((row) => (
        <div key={row.label} className="grid gap-1 py-2 sm:grid-cols-[14rem_1fr] sm:gap-4">
          <dt className="text-sm font-medium text-fg-muted">{row.label}</dt>
          <dd className="min-w-0">
            <code className="break-words rounded bg-bg-muted px-1.5 py-0.5 text-xs text-fg">
              {row.value}
            </code>
          </dd>
        </div>
      ))}
    </dl>
  );
}

function DeploymentFacts({ view }: { view: SettingsView }) {
  const facts = view.bootstrap ?? [];
  if (facts.length === 0) return null;
  return (
    <Card variant="bordered">
      <CardHeader
        title="Deployment (read-only)"
        description="Bootstrap configuration managed by the deployment environment. Secrets are shown only as configured/not configured."
      />
      <CardBody>
        <FactTable
          rows={facts.map((fact) => ({
            label: fact.label,
            value: fact.value ?? (fact.configured ? "configured" : "not configured"),
          }))}
        />
      </CardBody>
    </Card>
  );
}

function OperatorFacts({ facts }: { facts: OperatorSettings }) {
  return (
    <Card variant="bordered">
      <CardHeader
        title="Effective operator facts (read-only)"
        description="Resolved values currently in effect. A calibrated face model's measured thresholds, when present, override the face gates shown here."
      />
      <CardBody>
        <FactTable
          rows={[
            { label: "ASR backend", value: facts.asr_backend },
            { label: "ASR language", value: facts.asr_language ?? "auto (detect per episode)" },
            {
              label: "Voice floor / margin",
              value: `${facts.voice_floor} / ${facts.voice_margin}`,
            },
            { label: "Face floor / margin", value: `${facts.face_floor} / ${facts.face_margin}` },
            { label: "Queue names", value: facts.queue_names },
            { label: "Models directory", value: facts.models_dir },
          ]}
        />
      </CardBody>
    </Card>
  );
}

// ----------------------------------------------------------------- page

interface FieldErrors {
  [key: string]: string;
}

export function SettingsPage() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const settingsQuery = useQuery({
    queryKey: QUERY_KEYS.settings.view(),
    queryFn: ({ signal }) => api.getSettings(signal),
    retry: false,
  });
  const view = settingsQuery.data ?? null;

  const [draft, setDraft] = useState<Record<string, DraftValue>>({});
  const [secrets, setSecrets] = useState<Record<string, SecretDraft>>({});
  const [loadedRevision, setLoadedRevision] = useState<number | null>(null);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [summary, setSummary] = useState<ErrorSummaryItem[]>([]);
  const [conflict, setConflict] = useState(false);
  const [restartNotice, setRestartNotice] = useState<string[]>([]);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  // Group disclosure state: an explicit choice per anchor, the current hash
  // target and a field to focus once the error-summary link reveals its group.
  const [manualOpen, setManualOpen] = useState<Record<string, boolean>>({});
  const [hashTarget, setHashTarget] = useState(() =>
    typeof window === "undefined" ? "" : window.location.hash.replace(/^#/, ""),
  );
  const [pendingFocus, setPendingFocus] = useState<string | null>(null);
  const [pendingLeave, setPendingLeave] = useState<PendingLeave | null>(null);
  const [confirmDiscardAll, setConfirmDiscardAll] = useState(false);
  // The URL as of the last committed location, captured before any popstate
  // moves the browser away from it (see the in-app leave guard below).
  const currentUrlRef = useRef(typeof window === "undefined" ? "" : window.location.href);
  const allowNextPopStateRef = useRef(false);
  const scrolledHashRef = useRef<string | null>(null);

  const resetFrom = useCallback((next: SettingsView) => {
    setDraft(buildDraft(next));
    setSecrets(buildSecrets(next));
    setFieldErrors({});
    setLoadedRevision(next.revision);
  }, []);

  useEffect(() => {
    if (view && view.revision !== loadedRevision) {
      resetFrom(view);
    }
  }, [view, loadedRevision, resetFrom]);

  const fields = useMemo(() => (view ? fieldIndex(view) : new Map<string, SettingField>()), [view]);
  const fieldOrder = useMemo(() => (view ? allFields(view).map((field) => field.key) : []), [view]);
  const dirty = view ? isDirty(view, draft, secrets) : false;
  const hashGroup = useMemo(
    () => (view ? groupAnchorForHash(hashTarget, view) : null),
    [hashTarget, view],
  );
  const dirtyRef = useRef(dirty);

  useEffect(() => {
    dirtyRef.current = dirty;
  }, [dirty]);

  useEffect(() => {
    const update = () => {
      setHashTarget(window.location.hash.replace(/^#/, ""));
      currentUrlRef.current = window.location.href;
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  // A deep link resolves only after the settings query has rendered the
  // groups, which is later than the browser's native fragment scroll. Scroll
  // once per target, after the hash target's group is available (expanded by
  // the hash reason above); reduced motion gets an instant jump. A manually
  // collapsed group keeps the target hidden: do not mark it done, and retry
  // when the disclosure state changes so opening it still scrolls.
  useEffect(() => {
    if (!view || !hashTarget || !hashGroup) return;
    if (scrolledHashRef.current === hashTarget) return;
    const element = document.getElementById(hashTarget) ?? document.getElementById(hashGroup);
    if (!element || element.closest("[hidden]") !== null) return;
    scrolledHashRef.current = hashTarget;
    element.scrollIntoView({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "start",
    });
  }, [view, hashGroup, hashTarget, manualOpen]);

  // Keep the draft (including secret intents) inside the leave guard.
  useEffect(() => {
    if (!dirty) return;
    const onBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  // In-app departures bypass `beforeunload`: while dirty, re-push the settings
  // URL on Back/Forward to stay, confirm, and only then navigate back once -
  // the confirming navigation's own popstate is let through by the suppress
  // flag. Hash-only history moves stay in the page and keep the draft.
  useEffect(() => {
    const onPopState = () => {
      if (allowNextPopStateRef.current) {
        allowNextPopStateRef.current = false;
        return;
      }
      if (!dirtyRef.current || !currentUrlRef.current) return;
      const previous = new URL(currentUrlRef.current);
      const current = new URL(window.location.href);
      if (current.pathname === previous.pathname && current.search === previous.search) return;
      window.history.pushState(null, "", currentUrlRef.current);
      setPendingLeave({ kind: "back" });
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  // Sidebar/breadcrumb links are ordinary anchors, so the popstate guard above
  // never sees them. Capture same-origin link activations while dirty, hold
  // them until confirmed, and leave hash links (in-page jumps) alone.
  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      if (!dirtyRef.current) return;
      if (event.defaultPrevented || event.button !== 0) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const target = event.target;
      if (!(target instanceof Element)) return;
      const anchor = target.closest("a[href]");
      if (!(anchor instanceof HTMLAnchorElement)) return;
      if (anchor.target && anchor.target !== "_self") return;
      if (anchor.hasAttribute("download")) return;
      const href = anchor.getAttribute("href") ?? "";
      if (!href || href.startsWith("#")) return;
      const url = new URL(anchor.href, window.location.href);
      if (url.origin !== window.location.origin) return;
      // Same page (hash-only or identical): no draft is lost.
      if (url.pathname === window.location.pathname && url.search === window.location.search) {
        return;
      }
      event.preventDefault();
      setPendingLeave({
        kind: "link",
        to: `${appRelativePath(url.pathname)}${url.search}${url.hash}`,
      });
    };
    document.addEventListener("click", onClick, true);
    return () => document.removeEventListener("click", onClick, true);
  }, []);

  const confirmLeave = () => {
    const pending = pendingLeave;
    setPendingLeave(null);
    if (!pending) return;
    if (pending.kind === "back") {
      allowNextPopStateRef.current = true;
      window.history.back();
      return;
    }
    navigate(pending.to);
  };

  // Error-summary links focus their field directly; when the group was
  // manually collapsed the field is hidden at click time, so reveal the
  // group first and focus once the panel is visible again.
  useEffect(() => {
    if (!pendingFocus) return;
    const element = document.getElementById(pendingFocus);
    if (element instanceof HTMLElement && element.closest("[hidden]") === null) {
      element.focus();
      setPendingFocus(null);
    }
  }, [pendingFocus]);

  const clearNotices = (options?: { keepConflict?: boolean }) => {
    setFieldErrors({});
    setSummary([]);
    if (!options?.keepConflict) {
      setConflict(false);
    }
    setSaveMessage(null);
  };

  const setDraftValue = (key: string, value: DraftValue) => {
    setDraft((current) => ({ ...current, [key]: value }));
    // Keep a 409 conflict banner visible until reload/reset/successful save;
    // field-level validation is cleared as the operator edits.
    clearNotices({ keepConflict: true });
  };

  const setSecretValue = (key: string, value: SecretDraft) => {
    setSecrets((current) => ({ ...current, [key]: value }));
    clearNotices({ keepConflict: true });
  };

  // The draft S3 probe shared with the setup wizard's form: current draft
  // values plus any secret the operator typed (stored secrets stay blank and
  // are merged server-side). Nothing is persisted.
  const testS3Draft = () => {
    const text = (key: string): string | undefined => {
      const value = draft[key];
      return typeof value === "string" && value.trim() ? value.trim() : undefined;
    };
    const input: SettingsS3TestInput = {
      s3_endpoint_url: text("s3_endpoint_url"),
      s3_bucket: text("s3_bucket"),
      s3_region: text("s3_region"),
      s3_addressing_style: text("s3_addressing_style") as "path" | "virtual" | "auto" | undefined,
    };
    const access = secrets.s3_access_key ?? KEEP_SECRET;
    if (access.action === "replace" && access.value.trim()) {
      input.s3_access_key = access.value;
    }
    const secret = secrets.s3_secret_key ?? KEEP_SECRET;
    if (secret.action === "replace" && secret.value.trim()) {
      input.s3_secret_key = secret.value;
    }
    return api.testS3Settings(input);
  };

  const reset = () => {
    if (view) resetFrom(view);
    setRestartNotice([]);
    clearNotices();
  };

  const saveMut = useMutation({
    // Do not retain a settled mutation: its variables can hold secret plaintext.
    gcTime: 0,
    mutationFn: ({ revision, values }: { revision: number; values: Record<string, unknown> }) =>
      api.updateSettings(revision, values),
    onMutate: () => {
      setSaveMessage("Saving…");
    },
    onSuccess: (result) => {
      queryClient.setQueryData(QUERY_KEYS.settings.view(), result);
      setRestartNotice(result.restart_required ?? []);
      setSaveMessage("Settings saved.");
      setSummary([]);
      setFieldErrors({});
      setConflict(false);
    },
    onError: (err) => {
      setSaveMessage(null);
      const status = statusCode(err);
      if (status === 409) {
        setConflict(true);
        setSummary([]);
        setFieldErrors({});
        return;
      }
      const details =
        err instanceof ApiError
          ? Object.fromEntries(
              Object.entries(err.fields).map(([key, messages]) => [key, messages.join("; ")]),
            )
          : {};
      const mapped: FieldErrors = {};
      const formMessages: string[] = [];
      for (const [key, message] of Object.entries(details)) {
        const field = fields.get(key);
        if (field) {
          mapped[key] = `${field.label}: ${message}`;
        } else {
          formMessages.push(`${key}: ${message}`);
        }
      }
      if (Object.keys(mapped).length > 0 || formMessages.length > 0) {
        setFieldErrors(mapped);
        setSummary(errorSummaryItems(mapped, fieldOrder, formMessages));
        return;
      }
      setSummary([{ message: errorText(err, "Saving the settings failed.") }]);
    },
  });

  const save = (event: FormEvent) => {
    event.preventDefault();
    if (!view || !dirty) return;
    const localErrors: FieldErrors = {};
    for (const field of allFields(view)) {
      if (field.type !== "number" || field.secret) continue;
      const text = String(draft[field.key] ?? "").trim();
      if (text === "") continue;
      if (!Number.isFinite(Number(text))) {
        localErrors[field.key] = `${field.label}: must be a number`;
      }
    }
    // Enabling OIDC with a blank issuer/client/redirect would lock every
    // protected route (including this API) behind a fail-closed gate.
    const oidcEnabled = Boolean(draft.oidc_enabled ?? view.values.oidc_enabled);
    if (oidcEnabled) {
      for (const [key, label] of [
        ["oidc_issuer_url", "OIDC issuer URL"],
        ["oidc_client_id", "OIDC client ID"],
        ["oidc_redirect_uri", "OIDC redirect URI"],
      ] as const) {
        const value = draft[key] ?? view.values[key];
        if (!String(value ?? "").trim()) {
          localErrors[key] = `${label}: required when OIDC is enabled`;
        }
      }
    }
    if (Object.keys(localErrors).length > 0) {
      setFieldErrors(localErrors);
      setSummary(errorSummaryItems(localErrors, fieldOrder));
      return;
    }
    const values: Record<string, unknown> = {};
    for (const field of allFields(view)) {
      if (field.secret) continue;
      if (draft[field.key] === toDraft(field, view.values[field.key])) continue;
      values[field.key] = fromDraft(field, draft[field.key] ?? "");
    }
    for (const field of allFields(view)) {
      if (!field.secret) continue;
      const secret = secrets[field.key] ?? KEEP_SECRET;
      if (secret.action === "clear") values[field.key] = null;
      else if (secret.action === "replace" && secret.value.trim()) {
        values[field.key] = secret.value;
      }
    }
    if (Object.keys(values).length === 0) return;
    // Reset once settled: a mutation keeps its variables (including secret
    // plaintext) in the cache while it has observers.
    void saveMut
      .mutateAsync({ revision: view.revision, values })
      .catch(() => undefined)
      .finally(() => saveMut.reset());
  };

  const reload = async () => {
    const result = await settingsQuery.refetch();
    if (result.data) {
      resetFrom(result.data);
    }
    setConflict(false);
    setSummary([]);
    setSaveMessage(null);
  };

  const s3Query = useQuery({
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: ({ signal }) => api.s3Settings(signal),
    retry: false,
  });
  const setS3Status = useCallback(
    (next: SetupStatus) => {
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), next);
    },
    [queryClient],
  );
  const operatorQuery = useQuery({
    queryKey: QUERY_KEYS.setup.operator(),
    queryFn: ({ signal }) => api.operatorSettings(signal),
    enabled: view !== null,
    retry: false,
  });

  const restartLabels = restartNotice.map((key) => fields.get(key)?.label ?? key);
  const restartProcesses = Array.from(
    new Set(restartNotice.flatMap((key) => fields.get(key)?.restart_processes ?? [])),
  );

  return (
    <PageLayout
      title="Settings"
      subtitle="Runtime settings, object storage and deployment facts"
      breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }]} />}
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      {settingsQuery.isPending ? <Loading label="Loading settings…" /> : null}

      {settingsQuery.error ? (
        <div className="mb-4 space-y-3">
          <Alert variant="error" role="alert">
            {errorText(settingsQuery.error, "Could not load settings.")}
          </Alert>
          <Button variant="secondary" onClick={() => void settingsQuery.refetch()}>
            Try again
          </Button>
        </div>
      ) : null}

      {view ? (
        <div className="space-y-6">
          <div
            onClickCapture={(event) => {
              const target = event.target;
              if (!(target instanceof Element)) return;
              const link = target.closest('a[href^="#"]');
              if (!(link instanceof HTMLAnchorElement)) return;
              const fieldId = link.getAttribute("href")?.slice(1) ?? "";
              const key = fieldId.startsWith("setting-") ? fieldId.slice("setting-".length) : "";
              const anchor = view.sections
                .flatMap((section) => section.groups)
                .find((group) => group.fields.some((field) => field.key === key))?.anchor;
              if (!anchor) return;
              setManualOpen((current) => ({ ...current, [anchor]: true }));
              setPendingFocus(fieldId);
            }}
          >
            <ErrorSummary errors={summary} heading="There is a problem" documentTitle="Settings" />
          </div>

          {conflict ? (
            <Alert variant="error" role="alert">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span>
                  These settings changed elsewhere while you were editing (revision conflict).
                  Reload to see the latest values; your unsaved edits will be discarded.
                </span>
                <Button variant="secondary" onClick={() => void reload()}>
                  Reload settings
                </Button>
              </div>
            </Alert>
          ) : null}

          {restartNotice.length > 0 ? (
            <Alert variant="warn" role="status">
              Restart{" "}
              {restartProcesses.length > 0 ? restartProcesses.join(", ") : "the affected process"}{" "}
              to apply: {restartLabels.join(", ")}.
            </Alert>
          ) : null}

          {saveMessage && saveMessage !== "Saving…" ? (
            <Alert variant="success" role="status">
              {saveMessage}
            </Alert>
          ) : null}

          <SettingsNavSelect
            className="md:hidden"
            label="Jump to section"
            options={view.sections.map((section) => ({
              value: section.anchor,
              label: section.label,
            }))}
            value={
              view.sections.find(
                (section) =>
                  section.anchor === hashTarget ||
                  section.groups.some((group) => group.anchor === hashGroup),
              )?.anchor ??
              view.sections[0]?.anchor ??
              ""
            }
            onChange={(anchor) => {
              window.location.hash = anchor;
            }}
          />

          <form onSubmit={save} className="space-y-6 pb-24">
            {view.sections.map((section) => (
              <Card
                variant="bordered"
                key={section.id}
                id={section.anchor}
                className="scroll-mt-24"
              >
                <CardHeader title={section.label} description={section.description} />
                <CardBody className="space-y-2">
                  {section.groups.map((group) => {
                    const counts = groupCounts(
                      view,
                      group,
                      draft,
                      secrets,
                      fieldErrors,
                      restartNotice,
                    );
                    const active = conditionActive(group, draft, view);
                    const note = conditionNote(group, fields);
                    const expanded = shouldExpandGroup({
                      group,
                      manual: manualOpen[group.anchor],
                      hashTarget: hashGroup,
                      condition: active,
                      counts,
                    });
                    return (
                      <SettingsGroup
                        key={group.anchor}
                        id={group.anchor}
                        title={group.label}
                        description={
                          <>
                            {group.description}
                            {note && !active ? (
                              <span className="text-fg-faint"> {note}</span>
                            ) : null}
                          </>
                        }
                        headingLevel={3}
                        variant="plain"
                        open={expanded}
                        onOpenChange={(next) =>
                          setManualOpen((current) => ({ ...current, [group.anchor]: next }))
                        }
                        summary={<GroupSummary counts={counts} />}
                      >
                        {group.fields.map((field) => (
                          <Control
                            key={field.key}
                            field={field}
                            value={draft[field.key] ?? ""}
                            error={fieldErrors[field.key]}
                            configured={isSecretConfigured(view, field)}
                            storedError={view.secret_errors?.[field.key]}
                            secret={secrets[field.key] ?? KEEP_SECRET}
                            onChange={(value) => setDraftValue(field.key, value)}
                            onSecretChange={(value) => setSecretValue(field.key, value)}
                          />
                        ))}
                        {group.id === "s3" ? (
                          <>
                            <S3ConnectionForm probe={testS3Draft} />
                            {s3Query.data ? (
                              <ModelArtifacts status={s3Query.data} onStatus={setS3Status} />
                            ) : s3Query.error ? (
                              <Alert variant="error" role="alert">
                                {errorText(s3Query.error, "Could not load model artifact status.")}
                              </Alert>
                            ) : (
                              <Loading label="Loading model artifacts…" />
                            )}
                          </>
                        ) : null}
                      </SettingsGroup>
                    );
                  })}
                </CardBody>
              </Card>
            ))}

            <SettingsSaveBar
              dirty={dirty}
              saving={saveMut.isPending}
              onDiscard={reset}
              onDiscardAll={() => setConfirmDiscardAll(true)}
              summary={
                <span>
                  {dirty ? "Unsaved changes" : "No unsaved changes"}
                  {view.revision > 0 ? ` · revision ${view.revision}` : ""}
                </span>
              }
            />
          </form>

          <ApiTokensCard authEnabled={Boolean(view.values.oidc_enabled)} />

          <DeploymentFacts view={view} />

          {operatorQuery.error ? (
            <Alert variant="error" role="alert">
              {errorText(operatorQuery.error, "Could not load operator facts.")}
            </Alert>
          ) : null}
          {operatorQuery.data ? <OperatorFacts facts={operatorQuery.data} /> : null}

          <ConfirmDialog
            open={pendingLeave !== null}
            title="Leave Settings?"
            description="Unsaved settings changes, including pending secret replacements or clears, will be lost. Leave Settings anyway?"
            confirmLabel="Discard changes"
            cancelLabel="Keep editing"
            onConfirm={confirmLeave}
            onCancel={() => setPendingLeave(null)}
            onOpenChange={(open) => {
              if (!open) setPendingLeave(null);
            }}
          />

          <ConfirmDialog
            open={confirmDiscardAll}
            title="Discard all changes?"
            description="Every unsaved change on this page, including pending secret replacements and clears, will be reset to the saved values."
            confirmLabel="Discard all changes"
            cancelLabel="Cancel"
            onConfirm={() => {
              setConfirmDiscardAll(false);
              reset();
            }}
            onCancel={() => setConfirmDiscardAll(false)}
            onOpenChange={(open) => {
              if (!open) setConfirmDiscardAll(false);
            }}
          />
        </div>
      ) : null}
    </PageLayout>
  );
}
