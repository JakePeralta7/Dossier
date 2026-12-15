import { useMutation } from "@tanstack/react-query";
import { Alert, Button, Dialog, Field, FileDropZone, Input, Meter, Select } from "@ui";
import { useEffect, useRef, useState } from "react";
import { api, type CreateResourceInput, type ReplaceResourceInput } from "../../api/client";
import type { Resource, ResourceKind } from "../../api/types";
import { acceptForKind, acceptHintForKind, kindLabel, RESOURCE_KINDS } from "./kinds";

interface MetadataDraft {
  attribution: string;
  license: string;
  tags: string;
}

const EMPTY_DRAFT: MetadataDraft = { attribution: "", license: "", tags: "" };

function draftFrom(metadata: Record<string, unknown>): MetadataDraft {
  const tags = metadata.tags;
  return {
    attribution: typeof metadata.attribution === "string" ? metadata.attribution : "",
    license: typeof metadata.license === "string" ? metadata.license : "",
    tags: Array.isArray(tags)
      ? tags.filter((tag): tag is string => typeof tag === "string").join(", ")
      : typeof tags === "string"
        ? tags
        : "",
  };
}

function draftJson(draft: MetadataDraft): Record<string, unknown> {
  const json: Record<string, unknown> = {};
  if (draft.attribution.trim()) json.attribution = draft.attribution.trim();
  if (draft.license.trim()) json.license = draft.license.trim();
  const tags = draft.tags
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);
  if (tags.length > 0) json.tags = tags;
  return json;
}

function sameDraft(left: MetadataDraft, right: MetadataDraft): boolean {
  return JSON.stringify(draftJson(left)) === JSON.stringify(draftJson(right));
}

function MetadataFields({
  draft,
  onChange,
  disabled,
}: {
  draft: MetadataDraft;
  onChange: (draft: MetadataDraft) => void;
  disabled: boolean;
}) {
  return (
    <>
      <Field label="Attribution">
        <Input
          value={draft.attribution}
          disabled={disabled}
          onChange={(event) => onChange({ ...draft, attribution: event.target.value })}
        />
      </Field>
      <Field label="Licence">
        <Input
          value={draft.license}
          disabled={disabled}
          onChange={(event) => onChange({ ...draft, license: event.target.value })}
        />
      </Field>
      <Field label="Tags" hint="Comma-separated.">
        <Input
          value={draft.tags}
          disabled={disabled}
          onChange={(event) => onChange({ ...draft, tags: event.target.value })}
        />
      </Field>
    </>
  );
}

export type ResourceUploadState =
  | { mode: "create"; kind: ResourceKind; file: File | null }
  | { mode: "replace"; resource: Resource; file: File | null };

export interface ResourceUploadDialogProps {
  showId: string;
  state: ResourceUploadState | null;
  onOpenChange: (open: boolean) => void;
  onSaved: (resource: Resource, message: string) => void;
}

/** Create a resource or replace one file. Uploads run over XHR with progress. */
export function ResourceUploadDialog({
  showId,
  state,
  onOpenChange,
  onSaved,
}: ResourceUploadDialogProps) {
  const open = state !== null;
  const replacing = state?.mode === "replace";
  const [kind, setKind] = useState<ResourceKind>("font");
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [draft, setDraft] = useState<MetadataDraft>(EMPTY_DRAFT);
  const initialDraft = useRef<MetadataDraft>(EMPTY_DRAFT);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const createMut = useMutation({
    mutationFn: (vars: { input: CreateResourceInput; onProgress?: (p: number) => void }) =>
      api.createResource(showId, vars.input, vars.onProgress),
  });
  const replaceMut = useMutation({
    mutationFn: (vars: {
      resourceId: string;
      input: ReplaceResourceInput;
      onProgress?: (p: number) => void;
    }) => api.replaceResource(showId, vars.resourceId, vars.input, vars.onProgress),
  });

  useEffect(() => {
    if (!state) return;
    if (state.mode === "create") {
      setKind(state.kind);
      setName("");
      setFile(state.file);
      setDraft(EMPTY_DRAFT);
      initialDraft.current = EMPTY_DRAFT;
    } else {
      setKind(state.resource.kind as ResourceKind);
      setName(state.resource.name);
      setFile(state.file);
      const next = draftFrom(state.resource.metadata);
      setDraft(next);
      initialDraft.current = next;
    }
    setProgress(null);
    setFormError(null);
    setBusy(false);
  }, [state]);

  // A closed dialog must never leave an upload running.
  useEffect(() => {
    if (!open) controllerRef.current?.abort();
  }, [open]);
  useEffect(() => () => controllerRef.current?.abort(), []);

  const close = (next: boolean) => {
    if (!next) controllerRef.current?.abort();
    onOpenChange(next);
  };

  const submit = async () => {
    if (!state || busy) return;
    setFormError(null);
    if (!file) {
      setFormError("Choose a file to upload.");
      return;
    }
    if (state.mode === "create" && !name.trim()) {
      setFormError("Give the resource a name.");
      return;
    }
    const json = draftJson(draft);
    const metadata =
      state.mode === "create"
        ? Object.keys(json).length > 0
          ? json
          : undefined
        : sameDraft(draft, initialDraft.current)
          ? undefined
          : json;

    const controller = new AbortController();
    controllerRef.current = controller;
    setBusy(true);
    setProgress(null);
    try {
      if (state.mode === "create") {
        const saved = await createMut.mutateAsync({
          input: { kind, name: name.trim(), metadata, file, signal: controller.signal },
          onProgress: setProgress,
        });
        onSaved(saved, `Resource “${saved.name}” added.`);
      } else {
        const saved = await replaceMut.mutateAsync({
          resourceId: state.resource.id,
          input: { metadata, file, signal: controller.signal },
          onProgress: setProgress,
        });
        onSaved(saved, `Resource “${saved.name}” replaced; the previous file is archived.`);
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      setFormError(error instanceof Error ? error.message : "The upload failed.");
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={close}
      title={replacing ? "Replace resource file" : "Add resource"}
      description={replacing ? "The current file is archived." : undefined}
      maxWidth="max-w-xl"
      footer={
        <>
          <Button variant="secondary" onClick={() => close(false)} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void submit()} loading={busy}>
            {replacing ? "Replace file" : "Upload resource"}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {replacing ? (
          <p className="text-sm text-fg-muted">
            Kind <span className="font-medium text-fg">{kindLabel(kind)}</span>
            {" · "}
            Name <span className="font-medium text-fg">{name}</span>
          </p>
        ) : (
          <Field label="Kind">
            <Select
              value={kind}
              disabled={busy}
              onChange={(event) => setKind(event.target.value as ResourceKind)}
            >
              {RESOURCE_KINDS.map((option) => (
                <option key={option.id} value={option.id}>
                  {option.label}
                </option>
              ))}
            </Select>
          </Field>
        )}

        {replacing ? null : (
          <Field label="Name" hint="Unique per kind for this show.">
            <Input
              value={name}
              disabled={busy}
              placeholder="Brand Serif"
              onChange={(event) => setName(event.target.value)}
            />
          </Field>
        )}

        <FileDropZone
          onFiles={(files) => setFile(files[0] ?? null)}
          accept={acceptForKind(kind)}
          disabled={busy}
          title={file ? file.name : "Drop the resource file here or click to browse"}
          hint={acceptHintForKind(kind)}
        />

        {busy ? (
          <Meter
            label={progress === null ? "Uploading…" : `Uploading… ${progress}%`}
            ariaLabel="Upload progress"
            value={progress ?? 0}
          />
        ) : null}

        <MetadataFields draft={draft} onChange={setDraft} disabled={busy} />

        {formError ? (
          <Alert variant="error" role="alert">
            {formError}
          </Alert>
        ) : null}
      </div>
    </Dialog>
  );
}

export interface ResourceEditDialogProps {
  showId: string;
  resource: Resource | null;
  onOpenChange: (open: boolean) => void;
  onSaved: (resource: Resource, message: string) => void;
}

/** Rename a resource and edit its attribution/licence/tags through PATCH. */
export function ResourceEditDialog({
  showId,
  resource,
  onOpenChange,
  onSaved,
}: ResourceEditDialogProps) {
  const [name, setName] = useState("");
  const [draft, setDraft] = useState<MetadataDraft>(EMPTY_DRAFT);
  const initialDraft = useRef<MetadataDraft>(EMPTY_DRAFT);
  const [busy, setBusy] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!resource) return;
    setName(resource.name);
    const next = draftFrom(resource.metadata);
    setDraft(next);
    initialDraft.current = next;
    setFormError(null);
    setBusy(false);
  }, [resource]);

  const updateMut = useMutation({
    mutationFn: (input: { name?: string; metadata?: Record<string, unknown> }) =>
      api.updateResource(showId, resource?.id ?? "", input),
  });

  const submit = async () => {
    if (!resource || busy) return;
    setFormError(null);
    const trimmed = name.trim();
    if (!trimmed) {
      setFormError("Give the resource a name.");
      return;
    }
    const input: { name?: string; metadata?: Record<string, unknown> } = {};
    if (trimmed !== resource.name) input.name = trimmed;
    if (!sameDraft(draft, initialDraft.current)) input.metadata = draftJson(draft);
    if (input.name === undefined && input.metadata === undefined) {
      onOpenChange(false);
      return;
    }
    setBusy(true);
    try {
      const saved = await updateMut.mutateAsync(input);
      onSaved(saved, `Resource “${saved.name}” updated.`);
    } catch (error) {
      setFormError(error instanceof Error ? error.message : "The update failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={resource !== null}
      onOpenChange={onOpenChange}
      title="Edit resource"
      footer={
        <>
          <Button variant="secondary" onClick={() => onOpenChange(false)} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={() => void submit()} loading={busy}>
            Save changes
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <Field label="Name" hint="Unique per kind for this show.">
          <Input value={name} disabled={busy} onChange={(event) => setName(event.target.value)} />
        </Field>
        <MetadataFields draft={draft} onChange={setDraft} disabled={busy} />
        {formError ? (
          <Alert variant="error" role="alert">
            {formError}
          </Alert>
        ) : null}
      </div>
    </Dialog>
  );
}

export interface ResourceArchiveDialogProps {
  showId: string;
  resource: Resource | null;
  onOpenChange: (open: boolean) => void;
  onArchived: (resource: Resource) => void;
}

/** Confirmation for archiving: pickers stop offering it, references keep resolving. */
export function ResourceArchiveDialog({
  showId,
  resource,
  onOpenChange,
  onArchived,
}: ResourceArchiveDialogProps) {
  const [busy, setBusy] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!resource) return;
    setFormError(null);
    setBusy(false);
  }, [resource]);

  const archiveMut = useMutation({
    mutationFn: () => api.archiveResource(showId, resource?.id ?? ""),
  });

  const submit = async () => {
    if (!resource || busy) return;
    setBusy(true);
    setFormError(null);
    try {
      const saved = await archiveMut.mutateAsync();
      onArchived(saved);
    } catch (error) {
      setFormError(error instanceof Error ? error.message : "The archive failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={resource !== null}
      onOpenChange={onOpenChange}
      title="Archive resource"
      description="Archived resources leave editor pickers. Restore it any time from Include archived."
      footer={
        <>
          <Button variant="secondary" onClick={() => onOpenChange(false)} disabled={busy}>
            Cancel
          </Button>
          <Button variant="danger" onClick={() => void submit()} loading={busy}>
            Archive
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        {resource ? (
          <p className="text-sm text-fg">
            <span className="font-medium">{resource.name}</span>
          </p>
        ) : null}
        {formError ? (
          <Alert variant="error" role="alert">
            {formError}
          </Alert>
        ) : null}
      </div>
    </Dialog>
  );
}
