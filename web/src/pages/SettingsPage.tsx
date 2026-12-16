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
  ErrorSummary,
  type ErrorSummaryItem,
  Field,
  FormField,
  Input,
  Loading,
  PageLayout,
  Select,
} from "@ui";
import { Cog } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import { ApiError } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type {
  OperatorSettings,
  SettingField,
  SettingsS3TestInput,
  SettingsView,
  SetupStatus,
} from "../api/types";
import { ModelArtifacts } from "./ModelArtifacts";
import { errorText, s3ErrorText, settingInputId } from "./settingsShared";

type DraftValue = string | boolean;

interface SecretDraft {
  action: "keep" | "replace" | "clear";
  value: string;
}

const KEEP_SECRET: SecretDraft = { action: "keep", value: "" };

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

// ------------------------------------------------------------ S3 probe

function S3TestConnection({
  getDraft,
  getSecret,
}: {
  getDraft: (key: string) => DraftValue | undefined;
  getSecret: (key: string) => SecretDraft;
}) {
  const [ok, setOk] = useState<boolean | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const testMut = useMutation({
    mutationFn: (input: SettingsS3TestInput) => api.testS3Settings(input),
  });

  const run = async () => {
    setOk(null);
    setErrorCode(null);
    setFailure(null);
    const text = (key: string): string | undefined => {
      const value = getDraft(key);
      return typeof value === "string" && value.trim() ? value.trim() : undefined;
    };
    const input: SettingsS3TestInput = {
      s3_endpoint_url: text("s3_endpoint_url"),
      s3_bucket: text("s3_bucket"),
      s3_region: text("s3_region"),
      s3_addressing_style: text("s3_addressing_style") as "path" | "virtual" | "auto" | undefined,
    };
    const access = getSecret("s3_access_key");
    if (access.action === "replace" && access.value.trim()) {
      input.s3_access_key = access.value;
    }
    const secret = getSecret("s3_secret_key");
    if (secret.action === "replace" && secret.value.trim()) {
      input.s3_secret_key = secret.value;
    }
    try {
      const result = await testMut.mutateAsync(input);
      setOk(result.ok);
      setErrorCode(result.error_code ?? null);
    } catch (err) {
      setFailure(errorText(err, "The connection test could not run."));
    }
  };

  return (
    <div className="space-y-2 border-t border-border pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <h4 className="text-sm font-medium text-fg">Test connection</h4>
          <p className="text-xs text-fg-faint">
            Probes the values above (stored secrets are used when the secret fields are blank).
            Nothing is saved.
          </p>
        </div>
        <Button
          type="button"
          variant="secondary"
          onClick={() => void run()}
          loading={testMut.isPending}
          disabled={testMut.isPending}
        >
          Test connection
        </Button>
      </div>
      {ok === true ? (
        <Alert variant="success" role="status">
          Connection succeeded: the bucket answered a read-only check.
        </Alert>
      ) : null}
      {ok === false ? (
        <Alert variant="error" role="alert">
          {s3ErrorText(errorCode)}
        </Alert>
      ) : null}
      {failure ? (
        <Alert variant="error" role="alert">
          {failure}
        </Alert>
      ) : null}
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
  const dirty = view ? isDirty(view, draft, secrets) : false;

  const clearNotices = () => {
    setFieldErrors({});
    setSummary([]);
    setConflict(false);
    setSaveMessage(null);
  };

  const setDraftValue = (key: string, value: DraftValue) => {
    setDraft((current) => ({ ...current, [key]: value }));
    clearNotices();
  };

  const setSecretValue = (key: string, value: SecretDraft) => {
    setSecrets((current) => ({ ...current, [key]: value }));
    clearNotices();
  };

  const reset = () => {
    if (view) resetFrom(view);
    setRestartNotice([]);
    clearNotices();
  };

  const saveMut = useMutation({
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
      const details = err instanceof ApiError ? (err.fields ?? {}) : {};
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
        setSummary([
          ...Object.entries(mapped).map(([key, message]) => ({
            fieldId: settingInputId(key),
            message,
          })),
          ...formMessages.map((message) => ({ message })),
        ]);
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
      setSummary(
        Object.entries(localErrors).map(([key, message]) => ({
          fieldId: settingInputId(key),
          message,
        })),
      );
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
    saveMut.mutate({ revision: view.revision, values });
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
          <ErrorSummary errors={summary} documentTitle="Settings" />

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

          <form onSubmit={save} className="space-y-6">
            {view.sections.map((section) => (
              <Card variant="bordered" key={section.id}>
                <CardHeader title={section.label} description={section.description} />
                <CardBody className="space-y-6">
                  {section.groups.map((group) => (
                    <div key={group.id} className="min-w-0 space-y-4">
                      <div>
                        <h3 className="text-sm font-semibold text-fg">{group.label}</h3>
                        <p className="text-xs text-fg-faint">{group.description}</p>
                      </div>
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
                          <S3TestConnection
                            getDraft={(key) => draft[key]}
                            getSecret={(key) => secrets[key] ?? KEEP_SECRET}
                          />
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
                    </div>
                  ))}
                </CardBody>
              </Card>
            ))}

            <div className="sticky bottom-0 z-sticky border-t border-border bg-bg-surface/95 py-3 backdrop-blur">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-sm text-fg-muted">
                  {dirty ? "Unsaved changes" : "No unsaved changes"}
                  {view.revision > 0 ? ` · revision ${view.revision}` : ""}
                </span>
                <div className="flex flex-wrap gap-2">
                  <Button
                    type="button"
                    variant="secondary"
                    onClick={reset}
                    disabled={!dirty || saveMut.isPending}
                  >
                    Reset
                  </Button>
                  <Button type="submit" loading={saveMut.isPending} disabled={!dirty}>
                    Save changes
                  </Button>
                </div>
              </div>
            </div>
          </form>

          <DeploymentFacts view={view} />

          {operatorQuery.error ? (
            <Alert variant="error" role="alert">
              {errorText(operatorQuery.error, "Could not load operator facts.")}
            </Alert>
          ) : null}
          {operatorQuery.data ? <OperatorFacts facts={operatorQuery.data} /> : null}
        </div>
      ) : null}
    </PageLayout>
  );
}
