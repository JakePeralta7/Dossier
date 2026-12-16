import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Breadcrumbs, Card, CardBody, CardHeader, Loading, PageLayout } from "@ui";
import { Cog } from "lucide-react";
import { useCallback } from "react";
import { api } from "../api/client";
import { ApiError } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { OperatorSettings, SetupStatus } from "../api/types";
import { resolveWidgetSlots, type WidgetA11yContract, type WidgetSlot } from "../core/registry";
import { formatBytes } from "../features/resources/kinds";
import { ModelArtifacts } from "./ModelArtifacts";
import { SetupWizard } from "./SetupWizard";
import { errorText } from "./settingsShared";

interface SettingRow {
  label: string;
  value: string;
  hint?: string;
}

function SettingTable({ rows }: { rows: SettingRow[] }) {
  return (
    <dl className="divide-y divide-border">
      {rows.map((row) => (
        <div key={row.label} className="grid gap-1 py-3 sm:grid-cols-[12rem_1fr] sm:gap-4">
          <dt className="text-sm font-medium text-fg">{row.label}</dt>
          <dd>
            <code className="rounded bg-bg-muted px-1.5 py-0.5 text-xs text-fg">{row.value}</code>
            {row.hint ? <p className="mt-1 text-xs text-fg-subtle">{row.hint}</p> : null}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function s3Rows(status: SetupStatus | null): SettingRow[] {
  const present = (value: boolean) => (value ? "stored on the config volume" : "not stored");
  return [
    {
      label: "Endpoint",
      value: status?.s3_endpoint_url ?? "not configured",
    },
    { label: "Bucket", value: status?.s3_bucket ?? "not configured" },
    { label: "Region", value: status?.s3_region ?? "not configured" },
    { label: "Addressing style", value: status?.s3_addressing_style ?? "not configured" },
    { label: "Access key", value: present(status?.access_key_present ?? false) },
    { label: "Secret key", value: present(status?.secret_key_present ?? false) },
  ];
}

const OPERATOR_HINT = "Set via DOSSIER_* environment variables; restart workers to apply.";

function onOff(value: boolean): string {
  return value ? "on" : "off";
}

function OperatorCard({
  title,
  description,
  rows,
}: {
  title: string;
  description?: string;
  rows: SettingRow[];
}) {
  return (
    <Card variant="bordered">
      <CardHeader title={title} description={description} />
      <CardBody>
        <SettingTable rows={rows} />
      </CardBody>
    </Card>
  );
}

function languageRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "ASR backend", value: facts.asr_backend },
    {
      label: "ASR language",
      value: facts.asr_language ?? "auto",
      hint: facts.asr_language ? undefined : "Detected per episode when auto",
    },
  ];
}

function thresholdRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "Voice floor", value: String(facts.voice_floor) },
    { label: "Voice margin", value: String(facts.voice_margin) },
    { label: "Face floor", value: String(facts.face_floor) },
    { label: "Face margin", value: String(facts.face_margin) },
  ];
}

function backendRows(facts: OperatorSettings): SettingRow[] {
  return [
    { label: "Face detector", value: facts.face_backend },
    { label: "Diarizer", value: facts.diarizer_backend },
    { label: "Active speaker (ASD)", value: facts.asd_backend },
    { label: "Voice embeddings", value: facts.voice_backend },
    { label: "Face embeddings", value: facts.face_embed_backend ?? "not configured" },
    { label: "Voice activity (VAD)", value: facts.vad_backend },
    { label: "ASD included", value: onOff(facts.include_asd) },
    { label: "ASD aggregation", value: facts.asd_aggregation },
    { label: "ASD smoothing frames", value: String(facts.asd_smoothing_frames) },
    { label: "ASD competition", value: onOff(facts.asd_competition) },
    { label: "ASD tracked crops", value: onOff(facts.asd_tracked_crops) },
    { label: "Voice window", value: `${facts.voice_window_s}s` },
    { label: "Voice minimum window", value: `${facts.voice_min_window_s}s` },
    { label: "Voice maximum windows", value: String(facts.voice_max_windows) },
  ];
}

function pathLimitRows(facts: OperatorSettings): SettingRow[] {
  return [
    {
      label: "Upload size cap",
      value: formatBytes(facts.upload_max_bytes),
    },
    { label: "Upload file cap", value: String(facts.upload_max_files) },
    { label: "Queues", value: facts.queue_names },
  ];
}

/** Declared operator section slot: card title/label plus the pure row builder. */
export interface OperatorSectionSlot extends WidgetSlot<OperatorSettings> {
  description?: string;
  rows: (facts: OperatorSettings) => SettingRow[];
}

const OPERATOR_SECTION_A11Y: WidgetA11yContract = {
  headingLevel: 2,
  keyboard: [],
  motion: "none",
  liveRegion: "none",
};

/**
 * The Settings operator sections registry, ordered as rendered. Card titles,
 * descriptions, row builders and a11y contracts live in this one list; the
 * page renders whichever slots resolve for the loaded operator facts.
 */
export const OPERATOR_SECTIONS: readonly OperatorSectionSlot[] = [
  {
    id: "language",
    label: "Language & speech",
    order: 10,
    rows: languageRows,
    a11y: OPERATOR_SECTION_A11Y,
  },
  {
    id: "thresholds",
    label: "Matching thresholds",
    order: 20,
    description:
      "Calibrated model thresholds, when present, override these settings and are shown in Identity review.",
    rows: thresholdRows,
    a11y: OPERATOR_SECTION_A11Y,
  },
  {
    id: "backends",
    label: "Backends",
    order: 30,
    rows: backendRows,
    a11y: OPERATOR_SECTION_A11Y,
  },
  {
    id: "limits",
    label: "Limits & queues",
    order: 40,
    description: "Upload caps and worker queues.",
    rows: pathLimitRows,
    a11y: OPERATOR_SECTION_A11Y,
  },
];

export function SettingsPage() {
  const queryClient = useQueryClient();
  const setupQuery = useQuery({
    queryKey: QUERY_KEYS.setup.status(),
    queryFn: ({ signal }) => api.setupStatus(signal),
    retry: false,
  });
  const setup404 = setupQuery.error instanceof ApiError && setupQuery.error.status === 404;
  const needsS3 = setupQuery.data?.setup_complete === true || setup404;
  const s3Query = useQuery({
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: ({ signal }) => api.s3Settings(signal),
    enabled: needsS3,
    retry: false,
  });
  const status: SetupStatus | null = needsS3 ? (s3Query.data ?? null) : (setupQuery.data ?? null);
  const loading = setupQuery.isPending || (needsS3 && s3Query.isPending);
  const loadError: string | null =
    setupQuery.error && !setup404
      ? errorText(setupQuery.error, "Could not load setup status.")
      : s3Query.error
        ? errorText(s3Query.error, "Could not load storage settings.")
        : null;
  const setStatus = useCallback(
    (next: SetupStatus) => {
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), next);
    },
    [queryClient],
  );

  // Operator facts load independently of the S3 facts above: a failure here
  // surfaces as its own inline error and never blanks the S3 card. Gate on a
  // loaded, setup-complete status: when the initial load failed (status is
  // null) the operator fetch must not fire a second, stacked alert.
  const showOperator = !loading && status?.setup_complete === true;
  const operatorQuery = useQuery({
    queryKey: QUERY_KEYS.setup.operator(),
    queryFn: ({ signal }) => api.operatorSettings(signal),
    enabled: showOperator,
    retry: false,
  });
  const operator: OperatorSettings | null = operatorQuery.data ?? null;
  const operatorError: string | null = operatorQuery.error
    ? errorText(operatorQuery.error, "Could not load operator settings.")
    : null;

  if (loading) {
    return (
      <PageLayout
        title="Settings"
        subtitle="Object storage (S3)"
        breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }]} />}
        icon={<Cog className="text-fg-muted" size={22} />}
      >
        <Loading label="Loading settings…" />
      </PageLayout>
    );
  }

  if (status && !status.setup_complete) {
    return <SetupWizard status={status} />;
  }

  return (
    <PageLayout
      title="Settings"
      subtitle="Object storage and read-only operator settings"
      breadcrumbs={<Breadcrumbs items={[{ label: "Settings" }]} />}
      icon={<Cog className="text-fg-muted" size={22} />}
    >
      {loadError ? (
        <div className="mb-4">
          <Alert variant="error" role="alert">
            {loadError}
          </Alert>
        </div>
      ) : null}

      <div className="mb-4">
        <Alert variant="warn" role="status">
          Storage credentials are rotated host-side only: replace the files under{" "}
          <code className="text-xs">/config/secrets/</code>, then restart workers — also after a
          first-run setup if workers were already running.
        </Alert>
      </div>

      <div>
        <Card variant="bordered">
          <CardHeader
            title="Object storage (S3)"
            description="Configured by the first-run wizard; credential values are never shown."
          />
          <CardBody>
            <SettingTable rows={s3Rows(status)} />
            {status ? <ModelArtifacts status={status} onStatus={setStatus} /> : null}
          </CardBody>
        </Card>
      </div>

      {operatorError ? (
        <div className="mt-4">
          <Alert variant="error" role="alert">
            {operatorError}
          </Alert>
        </div>
      ) : null}

      {operator ? (
        <div className="mt-4 space-y-4">
          <p className="text-xs text-fg-subtle">{OPERATOR_HINT}</p>
          {resolveWidgetSlots(OPERATOR_SECTIONS, operator).map((section) => (
            <OperatorCard
              key={section.id}
              title={section.label}
              description={section.description}
              rows={section.rows(operator)}
            />
          ))}
        </div>
      ) : null}
    </PageLayout>
  );
}
