import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Breadcrumbs,
  Button,
  Card,
  CardBody,
  CardHeader,
  type Column,
  DataTable,
  Dialog,
  EmptyState,
  Field,
  Input,
  PageLayout,
  Select,
  SelectField,
  Textarea,
} from "@ui";
import { Boxes, ChevronDown, ChevronRight, Plus } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import { errorText } from "../api/errors";
import { isEpisodeUuid } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { Model, ModelKind, TrainingRunCreate } from "../api/types";

type KindFilter = "" | ModelKind;
type RunTask = TrainingRunCreate["task"];

interface MetricSummary {
  der: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  asdF1: number | null;
  asdMap: number | null;
  worstFailure: string | null;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value != null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function asNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function summarize(metrics: Record<string, unknown>): MetricSummary {
  const der = asRecord(metrics.der);
  const identification = asRecord(metrics.identification);
  const micro = asRecord(identification?.micro);
  const asd = asRecord(metrics.asd);
  const asdAvailable = asd?.available === true;
  return {
    der: asNumber(der?.der),
    precision: asNumber(micro?.precision),
    recall: asNumber(micro?.recall),
    f1: asNumber(micro?.f1),
    asdF1: asdAvailable ? asNumber(asd?.f1) : null,
    asdMap: asdAvailable ? asNumber(asd?.map) : null,
    worstFailure: typeof metrics.worst_failure === "string" ? metrics.worst_failure : null,
  };
}

function percent(value: number | null): string {
  return value == null ? "—" : `${(value * 100).toFixed(1)}%`;
}

const KIND_TONE: Record<ModelKind, "info" | "neutral" | "warning"> = {
  voice: "info",
  face: "neutral",
  asd: "warning",
};

const KIND_LABEL: Record<ModelKind, string> = {
  voice: "Voice",
  face: "Face",
  asd: "ASD",
};

function runNameCell(model: Model, expanded: string | null) {
  return (
    <span className="inline-flex items-center gap-1.5 text-start">
      {expanded === model.id ? (
        <ChevronDown size={14} className="text-fg-subtle" />
      ) : (
        <ChevronRight size={14} className="text-fg-subtle" />
      )}
      <span className="min-w-0">
        <span className="block truncate font-medium text-fg">{model.name}</span>
        <span className="block text-xs text-fg-muted">v{model.version}</span>
      </span>
    </span>
  );
}

function metricsCell(model: Model) {
  const summary = summarize(model.metrics);
  const hasMetrics = summary.der != null || summary.f1 != null || summary.asdF1 != null;
  if (!hasMetrics) {
    return <span className="text-xs text-fg-muted">No metrics</span>;
  }
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap gap-1.5">
        {summary.der != null ? (
          <Badge variant="neutral" title="Diarization error rate">
            DER {percent(summary.der)}
          </Badge>
        ) : null}
        {summary.f1 != null ? (
          <Badge
            variant="info"
            title={`Precision ${percent(summary.precision)} · Recall ${percent(summary.recall)}`}
          >
            ID F1 {percent(summary.f1)}
          </Badge>
        ) : null}
        {summary.asdF1 != null ? (
          <Badge variant="warning" title={`Average precision ${percent(summary.asdMap)}`}>
            ASD F1 {percent(summary.asdF1)} · mAP {percent(summary.asdMap)}
          </Badge>
        ) : null}
      </div>
      {summary.worstFailure ? (
        <p className="max-w-md truncate text-xs text-fg-muted" title={summary.worstFailure}>
          {summary.worstFailure}
        </p>
      ) : null}
    </div>
  );
}

export function ModelsPage() {
  const queryClient = useQueryClient();
  const [kind, setKind] = useState<KindFilter>("");
  const [expanded, setExpanded] = useState<string | null>(null);
  const runsQuery = useQuery({
    queryKey: QUERY_KEYS.models.runs(kind || undefined),
    queryFn: ({ signal }) => api.listTrainingRuns(kind || undefined, 100, 0, signal),
  });
  const runs = runsQuery.data?.items ?? [];
  const loading = runsQuery.isPending;
  const error = runsQuery.error;
  const createRun = useMutation({
    mutationFn: (payload: TrainingRunCreate) => api.createTrainingRun(payload),
  });
  const [dialogOpen, setDialogOpen] = useState(false);
  const [runKind, setRunKind] = useState<ModelKind>("voice");
  const [runTask, setRunTask] = useState<RunTask>("eval");
  const [runName, setRunName] = useState("");
  const [runVersion, setRunVersion] = useState("");
  const [episodeId, setEpisodeId] = useState("");
  const [paramsText, setParamsText] = useState("");
  const [episodeError, setEpisodeError] = useState<string | null>(null);
  const [paramsError, setParamsError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [announcement, setAnnouncement] = useState("");

  const columns = useMemo<Column<Model>[]>(
    () => [
      {
        id: "name",
        header: "Run",
        sortable: true,
        sortValue: (model) => `${model.name} ${model.version}`,
        filterable: true,
        filterValue: (model) => `${model.name} ${model.version}`,
        cell: (model) => runNameCell(model, expanded),
      },
      {
        id: "kind",
        header: "Kind",
        sortable: true,
        filterable: true,
        cell: (model) => <Badge variant={KIND_TONE[model.kind]}>{KIND_LABEL[model.kind]}</Badge>,
      },
      {
        id: "metrics",
        header: "Metrics",
        cell: (model) => metricsCell(model),
      },
      {
        id: "created_at",
        header: "Created",
        sortable: true,
        sortValue: (model) => model.created_at,
        cell: (model) => (
          <span className="whitespace-nowrap text-xs text-fg-muted">
            {new Date(model.created_at).toLocaleString()}
          </span>
        ),
      },
    ],
    [expanded],
  );

  const toggle = (model: Model) => {
    setExpanded((current) => (current === model.id ? null : model.id));
  };

  const openNewRun = () => {
    setRunKind(kind || "voice");
    setRunTask("eval");
    setRunName("");
    setRunVersion("");
    setEpisodeId("");
    setParamsText("");
    setEpisodeError(null);
    setParamsError(null);
    setFormError(null);
    setDialogOpen(true);
  };

  const closeDialog = (nextOpen: boolean) => {
    if (!nextOpen && submitting) return;
    setDialogOpen(nextOpen);
    if (!nextOpen) {
      setEpisodeError(null);
      setParamsError(null);
      setFormError(null);
    }
  };

  const submitRun = async () => {
    if (submitting) return;
    setEpisodeError(null);
    setParamsError(null);
    setFormError(null);

    const trimmedName = runName.trim();
    const trimmedVersion = runVersion.trim();
    if (!trimmedName || !trimmedVersion) {
      setFormError("Give the run a name and a version.");
      return;
    }

    const trimmedEpisode = episodeId.trim();
    if (trimmedEpisode && !isEpisodeUuid(trimmedEpisode)) {
      setEpisodeError(
        "Enter a valid episode UUID, or leave this blank and set params.dataset_dir.",
      );
      return;
    }

    let params: Record<string, unknown> = {};
    const trimmedParams = paramsText.trim();
    if (trimmedParams) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(trimmedParams) as unknown;
      } catch {
        setParamsError("Params must be valid JSON.");
        return;
      }
      if (parsed == null || typeof parsed !== "object" || Array.isArray(parsed)) {
        setParamsError("Params must be a JSON object.");
        return;
      }
      params = parsed as Record<string, unknown>;
    }

    const payload: TrainingRunCreate = {
      kind: runKind,
      name: trimmedName,
      version: trimmedVersion,
      task: runTask,
      ...(trimmedEpisode ? { episode_id: trimmedEpisode } : {}),
      params,
    };

    setSubmitting(true);
    try {
      const result = await createRun.mutateAsync(payload);
      setDialogOpen(false);
      setAnnouncement(`Run started: ${result.model.name} v${result.model.version}.`);
      setKind(result.model.kind);
      await queryClient.invalidateQueries({ queryKey: QUERY_KEYS.models.all() });
    } catch (err) {
      setFormError(errorText(err, "Could not start the run."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <PageLayout
      title="Models"
      subtitle="Runs and metrics"
      breadcrumbs={<Breadcrumbs items={[{ label: "Models" }]} />}
      icon={<Boxes className="text-fg-muted" size={22} />}
      actions={
        <Button onClick={openNewRun} className="touch-target">
          <Plus size={16} /> New run
        </Button>
      }
    >
      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>
      <Card variant="bordered" padding="none">
        <CardHeader
          title="Models"
          description="Eval runs store DER and identification metrics from the held-out episode; the train profile writes them."
        />
        <CardBody>
          <div className="mb-4 w-40">
            <SelectField
              id="run-kind"
              label="Kind"
              value={kind}
              onChange={(value) => setKind(value as KindFilter)}
              options={[
                { value: "", label: "All kinds" },
                { value: "voice", label: KIND_LABEL.voice },
                { value: "face", label: KIND_LABEL.face },
                { value: "asd", label: KIND_LABEL.asd },
              ]}
            />
          </div>
          {!loading && !error && runs.length === 0 ? (
            <EmptyState
              title="No model runs"
              icon={<Boxes size={28} />}
              action={
                <Button onClick={openNewRun} className="touch-target">
                  <Plus size={16} /> New run
                </Button>
              }
            />
          ) : (
            <DataTable
              data={runs}
              columns={columns}
              keyExtractor={(model) => model.id}
              loading={loading}
              error={error}
              onRetry={() => void runsQuery.refetch()}
              onRowClick={toggle}
              isRowExpanded={(model) => expanded === model.id}
              renderExpandedRow={(model) =>
                model.path ? (
                  <p className="text-xs text-fg-muted">Artifact models/{model.path}</p>
                ) : null
              }
              renderCard={(model) => {
                const isExpanded = expanded === model.id;
                return (
                  <div className="px-4 py-3">
                    <button
                      type="button"
                      aria-expanded={isExpanded}
                      onClick={() => toggle(model)}
                      className="focus-ring touch-target flex w-full cursor-pointer items-center gap-1.5 rounded-sm text-start"
                    >
                      {isExpanded ? (
                        <ChevronDown size={14} className="shrink-0 text-fg-subtle" />
                      ) : (
                        <ChevronRight size={14} className="shrink-0 text-fg-subtle" />
                      )}
                      <span className="min-w-0">
                        <span className="block truncate font-medium text-fg">{model.name}</span>
                        <span className="block text-xs text-fg-muted">v{model.version}</span>
                      </span>
                    </button>
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <Badge variant={KIND_TONE[model.kind]}>{KIND_LABEL[model.kind]}</Badge>
                      <span className="text-xs text-fg-muted">
                        {new Date(model.created_at).toLocaleString()}
                      </span>
                    </div>
                    <div className="mt-2">{metricsCell(model)}</div>
                    {isExpanded && model.path ? (
                      <p className="mt-2 text-xs text-fg-muted">Artifact models/{model.path}</p>
                    ) : null}
                  </div>
                );
              }}
              pageSize={25}
            />
          )}
        </CardBody>
      </Card>

      <Dialog
        open={dialogOpen}
        onOpenChange={closeDialog}
        title="Start a run"
        footer={
          <div className="flex justify-end gap-2">
            <Button
              variant="ghost"
              className="touch-target"
              onClick={() => closeDialog(false)}
              disabled={submitting}
            >
              Cancel
            </Button>
            <Button className="touch-target" onClick={() => void submitRun()} loading={submitting}>
              Start run
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Kind">
              <Select
                value={runKind}
                disabled={submitting}
                onChange={(event) => setRunKind(event.target.value as ModelKind)}
              >
                <option value="voice">{KIND_LABEL.voice}</option>
                <option value="face">{KIND_LABEL.face}</option>
                <option value="asd">{KIND_LABEL.asd}</option>
              </Select>
            </Field>
            <Field label="Task" hint="Training is supported for voice and ASD only.">
              <Select
                value={runTask}
                disabled={submitting}
                onChange={(event) => setRunTask(event.target.value as RunTask)}
              >
                <option value="eval">Eval</option>
                <option value="train">Train</option>
              </Select>
            </Field>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Name">
              <Input
                value={runName}
                disabled={submitting}
                placeholder="voice-eval"
                autoFocus
                onChange={(event) => setRunName(event.target.value)}
              />
            </Field>
            <Field label="Version">
              <Input
                value={runVersion}
                disabled={submitting}
                placeholder="1"
                onChange={(event) => setRunVersion(event.target.value)}
              />
            </Field>
          </div>
          <Field
            label="Episode ID"
            hint="Optional; or set params.dataset_dir (a bucket-relative prefix)."
            error={episodeError ?? undefined}
          >
            <Input
              value={episodeId}
              disabled={submitting}
              placeholder="123e4567-e89b-12d3-a456-426614174000"
              onChange={(event) => {
                setEpisodeId(event.target.value);
                setEpisodeError(null);
              }}
            />
          </Field>
          <Field
            label="Params (JSON)"
            hint="Optional JSON object passed to the worker unchanged."
            error={paramsError ?? undefined}
          >
            <Textarea
              value={paramsText}
              disabled={submitting}
              rows={5}
              placeholder='{"dataset_dir": "shows/s/ep1"}'
              className="font-mono text-xs"
              onChange={(event) => {
                setParamsText(event.target.value);
                setParamsError(null);
              }}
            />
          </Field>
          {formError ? (
            <Alert variant="error" role="alert">
              {formError}
            </Alert>
          ) : null}
        </div>
      </Dialog>
    </PageLayout>
  );
}
