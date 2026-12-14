import {
  Alert,
  Badge,
  Button,
  Card,
  CardBody,
  CardHeader,
  CheckboxField,
  Combobox,
  type ComboboxOption,
} from "@ui";
import { useEffect, useId, useState } from "react";
import type { CarryoverSelectionInput } from "../../api/client";
import { formatDuration } from "../../api/format";
import type { CarryoverPreview, CarryoverPreviewRow, Person } from "../../api/types";

export interface CarryoverPanelProps {
  preview: CarryoverPreview;
  people: Person[];
  saving: boolean;
  error: string | null;
  onConfirm: (selections: CarryoverSelectionInput[]) => void;
}

const TIER_LABELS: Record<
  string,
  { label: string; variant: "success" | "info" | "warning" | "neutral" }
> = {
  agree: { label: "Template and title agree", variant: "success" },
  template_only: { label: "Template only", variant: "info" },
  title_only: { label: "Title only", variant: "info" },
  slot_only: { label: "Slot only", variant: "warning" },
  conflict: { label: "Conflict", variant: "warning" },
  none: { label: "No proposal", variant: "neutral" },
};

function initialPersons(preview: CarryoverPreview): Record<string, string> {
  const persons: Record<string, string> = {};
  for (const row of preview.rows) {
    persons[row.cluster] =
      row.proposed_person_id ?? row.title_person_id ?? row.template_person_id ?? "";
  }
  return persons;
}

function initialSelected(preview: CarryoverPreview): Set<string> {
  // Only agree rows are ever pre-checked; everything else needs an
  // explicit per-row tick from the operator.
  return new Set(preview.rows.filter((row) => row.precheckable).map((row) => row.cluster));
}

/**
 * Previewed mic-mapping carry-over from the latest prior episode.
 *
 * Nothing is written until the operator ticks rows, adjusts any row's
 * person, attests that cast and mic seating match the template episode,
 * and confirms. Face assignment and voiceprint enrolment remain separate
 * per-episode flows and are never implied by confirming here.
 */
export function CarryoverPanel({ preview, people, saving, error, onConfirm }: CarryoverPanelProps) {
  const idPrefix = useId().replace(/:/g, "");
  const [selected, setSelected] = useState<Set<string>>(() => initialSelected(preview));
  const [personByCluster, setPersonByCluster] = useState<Record<string, string>>(() =>
    initialPersons(preview),
  );
  const [attested, setAttested] = useState(false);

  // A fresh preview is a fresh decision surface: selections, overrides and
  // the attestation never carry across one, so a stale tick can never
  // confirm against a changed template.
  useEffect(() => {
    setSelected(initialSelected(preview));
    setPersonByCluster(initialPersons(preview));
    setAttested(false);
  }, [preview]);

  const templateName = preview.template_episode_title ?? "the previous episode";
  const options: ComboboxOption[] = [
    { value: "", label: "Unassigned", description: "Clear the row selection" },
    ...people.map((person) => ({
      value: person.id,
      label: person.name,
      description: person.role || undefined,
    })),
  ];

  const toggle = (cluster: string, checked: boolean) => {
    setSelected((current) => {
      const next = new Set(current);
      if (checked) next.add(cluster);
      else next.delete(cluster);
      return next;
    });
  };

  const checkedRows = preview.rows.filter((row) => selected.has(row.cluster));
  const selections: CarryoverSelectionInput[] = checkedRows
    .filter((row) => personByCluster[row.cluster])
    .map((row) => ({ cluster: row.cluster, person_id: personByCluster[row.cluster] }));
  const personIds = selections.map((selection) => selection.person_id);
  const duplicatePerson = new Set(personIds).size !== personIds.length;
  const everyCheckedHasPerson = checkedRows.every((row) => personByCluster[row.cluster]);
  const canConfirm =
    attested && checkedRows.length > 0 && everyCheckedHasPerson && !duplicatePerson && !saving;

  const rowDetail = (row: CarryoverPreviewRow) => {
    const proposals = [
      row.template_person_name ? "Template: " + row.template_person_name : null,
      row.title_person_name ? "Title: " + row.title_person_name : null,
    ].filter((part): part is string => part !== null);
    return proposals.length > 0 ? proposals.join(" · ") : "No proposal";
  };

  return (
    <Card variant="bordered" padding="none">
      <CardHeader
        title={"Carry over mic mapping from " + templateName}
        description="Latest prior episode in this show; only rows where template and mic title agree are pre-checked."
      />
      <CardBody>
        <div className="space-y-3">
          {error ? <Alert variant="danger">{error}</Alert> : null}
          <ul aria-label="Carry-over mic mappings" className="space-y-3">
            {preview.rows.map((row) => {
              const tier = TIER_LABELS[row.tier] ?? TIER_LABELS.none;
              return (
                <li
                  key={row.cluster}
                  className="flex items-start gap-3 rounded-sm border border-border bg-bg-muted p-3"
                >
                  <CheckboxField
                    id={idPrefix + "-include-" + row.cluster}
                    label={"Include " + row.mic_key + " mic"}
                    checked={selected.has(row.cluster)}
                    onChange={(checked) => toggle(row.cluster, checked)}
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <p className="text-sm font-medium text-fg">
                      {row.mic_key.toUpperCase()}
                      <span className="text-fg-muted"> · {row.cluster}</span>
                    </p>
                    <p className="text-xs text-fg-muted">
                      {rowDetail(row)}
                      {row.stream_index != null ? " · stream " + row.stream_index : ""}
                      {row.container ? " · " + row.container : ""}
                    </p>
                    <p className="flex flex-wrap items-center gap-2 text-xs text-fg-muted">
                      <Badge variant={tier.variant}>{tier.label}</Badge>
                      <span>{row.reason}</span>
                    </p>
                    <p className="text-xs text-fg-muted">
                      {row.turn_count} turns · {formatDuration(row.duration_s)} speaking
                    </p>
                    <Combobox
                      label={"Person for " + row.mic_key + " mic"}
                      options={options}
                      value={personByCluster[row.cluster] ?? ""}
                      disabled={saving}
                      onChange={(personId) =>
                        setPersonByCluster((current) => ({ ...current, [row.cluster]: personId }))
                      }
                      placeholder="Unassigned"
                      emptyMessage="No people in the roster"
                    />
                  </div>
                </li>
              );
            })}
          </ul>
          {duplicatePerson ? (
            <p className="text-xs text-danger-700">
              Each person can be confirmed for only one mic in a carry-over batch.
            </p>
          ) : null}
          <CheckboxField
            id={idPrefix + "-attest"}
            label={"Same cast and mic seating as " + templateName + "?"}
            checked={attested}
            onChange={setAttested}
          />
          <p className="text-xs text-fg-muted">
            Face assignment and voiceprint enrolment stay per-episode flows; confirming this mic
            mapping does not clear them.
          </p>
          <div>
            <Button
              variant="primary"
              size="sm"
              disabled={!canConfirm}
              onClick={() => onConfirm(selections)}
            >
              Confirm selected mappings
            </Button>
          </div>
        </div>
      </CardBody>
    </Card>
  );
}
