import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardBody,
  CardHeader,
  CopyButton,
  Dialog,
  Field,
  Input,
  Loading,
  Select,
} from "@ui";
import { type FormEvent, useState } from "react";
import { api } from "../api/client";
import { QUERY_KEYS } from "../api/query-keys";
import type { ApiToken, ApiTokenCreated, ApiTokenInput } from "../api/types";

function errorText(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

const EXPIRY_DEFAULT_DAYS = 90;
const EXPIRY_MAX_DAYS = 365;

/** ISO expiry for *days* from now, with a minute of margin under the cap. */
function expiryIso(days: number): string {
  return new Date(Date.now() + days * 86_400_000 - 60_000).toISOString();
}

function formatTimestamp(value: string | null | undefined): string {
  if (!value) return "Never";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function scopeVariant(token: ApiToken): "warning" | "info" {
  return token.scopes.includes("write") ? "warning" : "info";
}

function tokenState(token: ApiToken): "revoked" | "rotation" | null {
  if (token.revoked_at) return "revoked";
  if (token.rotation_due) return "rotation";
  return null;
}

export interface ApiTokensCardProps {
  /** Tokens only exist while the OIDC gate is enabled. */
  authEnabled: boolean;
}

/**
 * Settings card for `dos_` API tokens: create (one-time reveal), list
 * metadata, revoke. The plaintext lives only in component state for the
 * reveal dialog - it is never persisted to storage or written back to a query
 * cache, and closing the dialog drops it.
 */
export function ApiTokensCard({ authEnabled }: ApiTokensCardProps) {
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [scope, setScope] = useState<"read" | "write">("read");
  const [expiryDays, setExpiryDays] = useState(String(EXPIRY_DEFAULT_DAYS));
  const [formError, setFormError] = useState<string | null>(null);
  const [reveal, setReveal] = useState<ApiTokenCreated | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiToken | null>(null);

  const tokensQuery = useQuery({
    queryKey: QUERY_KEYS.auth.tokens(),
    queryFn: ({ signal }) => api.listApiTokens(signal),
    enabled: authEnabled,
    retry: false,
  });

  const refresh = () => queryClient.invalidateQueries({ queryKey: QUERY_KEYS.auth.tokens() });

  const createMutation = useMutation({
    // The created response carries the one-time plaintext: never let it linger
    // in the MutationCache after the card unmounts (gcTime 0 removes it as soon
    // as it has no observers).
    gcTime: 0,
    mutationFn: (input: ApiTokenInput) => api.createApiToken(input),
    onSuccess: (created) => {
      setReveal(created);
      setName("");
      setScope("read");
      setExpiryDays(String(EXPIRY_DEFAULT_DAYS));
      setFormError(null);
      void refresh();
    },
  });

  const revokeMutation = useMutation({
    mutationFn: (tokenId: string) => api.revokeApiToken(tokenId),
    onSuccess: () => {
      setRevokeTarget(null);
      void refresh();
    },
  });

  // Drop the plaintext from both component state and the mutation cache.
  const closeReveal = () => {
    setReveal(null);
    createMutation.reset();
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = name.trim();
    const days = Number(expiryDays);
    if (!trimmed) {
      setFormError("Give the token a name so you can recognize it later.");
      return;
    }
    if (!Number.isInteger(days) || days < 1 || days > EXPIRY_MAX_DAYS) {
      setFormError(`Expiry must be a whole number of days between 1 and ${EXPIRY_MAX_DAYS}.`);
      return;
    }
    setFormError(null);
    createMutation.mutate({
      name: trimmed,
      scopes: [scope],
      expires_at: expiryIso(days),
    });
  };

  const items = tokensQuery.data?.items ?? [];
  const total = tokensQuery.data?.total ?? 0;

  return (
    <Card variant="bordered">
      <CardHeader
        title="API access tokens"
        description="Scoped bearer tokens for scripts, clients and MCP servers."
      />
      <CardBody className="space-y-5">
        {!authEnabled ? (
          <Alert variant="info" role="status">
            Enable OIDC authentication above to create API tokens. Tokens belong to the signed-in
            user, so they are unavailable while authentication is disabled.
          </Alert>
        ) : (
          <>
            <form onSubmit={submit} noValidate className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <Field id="api-token-name" label="Token name" hint="Shown in this list only.">
                  <Input
                    value={name}
                    maxLength={100}
                    placeholder="e.g. laptop-cli"
                    autoComplete="off"
                    onChange={(event) => setName(event.target.value)}
                  />
                </Field>
                <Field
                  id="api-token-scope"
                  label="Scopes"
                  hint="Write tokens can also read; default is read-only."
                >
                  <Select
                    value={scope}
                    onChange={(event) => setScope(event.target.value as "read" | "write")}
                  >
                    <option value="read">Read-only</option>
                    <option value="write">Read and write</option>
                  </Select>
                </Field>
                <Field
                  id="api-token-expiry"
                  label="Expires in (days)"
                  hint={`1-${EXPIRY_MAX_DAYS}; defaults to ${EXPIRY_DEFAULT_DAYS}. Expiry is required.`}
                >
                  <Input
                    type="number"
                    min={1}
                    max={EXPIRY_MAX_DAYS}
                    value={expiryDays}
                    onChange={(event) => setExpiryDays(event.target.value)}
                  />
                </Field>
              </div>
              {formError ? (
                <Alert variant="error" role="alert">
                  {formError}
                </Alert>
              ) : null}
              {createMutation.error ? (
                <Alert variant="error" role="alert">
                  {errorText(createMutation.error, "Could not create the API token.")}
                </Alert>
              ) : null}
              <Button type="submit" loading={createMutation.isPending}>
                Create token
              </Button>
            </form>

            <div className="space-y-3">
              {tokensQuery.isPending ? <Loading label="Loading API tokens…" /> : null}
              {tokensQuery.error ? (
                <Alert variant="error" role="alert">
                  {errorText(tokensQuery.error, "Could not load API tokens.")}
                </Alert>
              ) : null}
              {tokensQuery.data && items.length === 0 ? (
                <p className="text-sm text-fg-muted">No API tokens yet.</p>
              ) : null}
              {total > items.length ? (
                <p className="text-xs text-fg-muted">
                  Showing {items.length} of {total} tokens.
                </p>
              ) : null}
              {items.length > 0 ? (
                <ul className="space-y-3">
                  {items.map((token) => {
                    const state = tokenState(token);
                    return (
                      <li key={token.id} className="rounded-md border border-border p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex min-w-0 flex-wrap items-center gap-2">
                            <span className="text-sm font-medium text-fg">{token.name}</span>
                            <Badge variant={scopeVariant(token)}>{token.scopes.join(", ")}</Badge>
                            {state === "revoked" ? <Badge variant="danger">Revoked</Badge> : null}
                            {state === "rotation" ? (
                              <Badge variant="warning">Rotation due</Badge>
                            ) : null}
                          </div>
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            disabled={Boolean(token.revoked_at)}
                            onClick={() => setRevokeTarget(token)}
                          >
                            Revoke
                          </Button>
                        </div>
                        <dl className="mt-2 grid gap-1 text-xs text-fg-muted sm:grid-cols-2">
                          <div>
                            <dt className="inline font-medium">Created: </dt>
                            <dd className="inline">{formatTimestamp(token.created_at)}</dd>
                          </div>
                          <div>
                            <dt className="inline font-medium">Last used: </dt>
                            <dd className="inline">{formatTimestamp(token.last_used_at)}</dd>
                          </div>
                          <div>
                            <dt className="inline font-medium">Expires: </dt>
                            <dd className="inline">{formatTimestamp(token.expires_at)}</dd>
                          </div>
                          {token.revoked_at ? (
                            <div>
                              <dt className="inline font-medium">Revoked: </dt>
                              <dd className="inline">{formatTimestamp(token.revoked_at)}</dd>
                            </div>
                          ) : null}
                        </dl>
                      </li>
                    );
                  })}
                </ul>
              ) : null}
            </div>
          </>
        )}
      </CardBody>

      <Dialog
        open={reveal !== null}
        onOpenChange={(open) => {
          if (!open) closeReveal();
        }}
        title="API token created"
        description="Copy the token now - it is shown once and cannot be retrieved again."
        footer={<Button onClick={closeReveal}>Done</Button>}
      >
        {reveal ? (
          <div className="space-y-3">
            <Alert variant="warning" role="alert">
              Store this token in a secret manager. Anyone with it can act with the scopes you chose
              until it expires or is revoked.
            </Alert>
            <div className="flex min-w-0 items-center gap-2 rounded-md border border-border bg-bg-muted p-2">
              <code className="min-w-0 flex-1 break-all text-xs">{reveal.token}</code>
              <CopyButton value={reveal.token} showLabel />
            </div>
            <p className="text-xs text-fg-muted">
              Expires {formatTimestamp(reveal.expires_at)}. Scopes: {reveal.scopes.join(", ")}.
            </p>
          </div>
        ) : null}
      </Dialog>

      <Dialog
        open={revokeTarget !== null}
        onOpenChange={(open) => {
          if (!open) setRevokeTarget(null);
        }}
        title="Revoke API token"
        description={revokeTarget ? `"${revokeTarget.name}" stops working immediately.` : undefined}
        footer={
          <>
            <Button variant="secondary" onClick={() => setRevokeTarget(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={revokeMutation.isPending}
              onClick={() => revokeTarget && revokeMutation.mutate(revokeTarget.id)}
            >
              Revoke token
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <p className="text-sm text-fg-muted">
            Clients using this token lose access on their next request. This cannot be undone;
            create a new token instead.
          </p>
          {revokeMutation.error ? (
            <Alert variant="error" role="alert">
              {errorText(revokeMutation.error, "Could not revoke the API token.")}
            </Alert>
          ) : null}
        </div>
      </Dialog>
    </Card>
  );
}
