# Security policy

Dossier processes **biometric data** (voices and faces) and podcast masters that may not
be public. This file says how to report a security problem without putting that data at
risk. The operator data rules themselves live in
[docs/data-governance.md](docs/data-governance.md).

## Reporting a vulnerability

Do **not** open a public issue for a suspected security vulnerability.

Report it privately to the maintainer instead: contact the repository owner privately
via GitHub - the owner named in [`.github/CODEOWNERS`](.github/CODEOWNERS)
(`@JakePeralta7`). No dedicated security contact address is published in this
repository, so please use that private channel rather than inventing one.

Include, using synthetic data only (see below):

- the commit SHA (or exact tree) you tested, and the Compose files/backends in use;
- what the problem is and what an attacker who can reach the host could gain;
- step-by-step reproduction with synthetic fixtures, if you have one;
- anything you tried that did not work.

There is no published response-time commitment. Please allow reasonable time for a
fix before disclosing details anywhere else.

## Never attach real data

- Do **not** attach masters or other show media, biometric samples or templates
  (voiceprints, faceprints, embeddings), database dumps, logs containing paths or
  templates, config-volume files (`settings.json` archive, `oidc_state.key`),
  `DOSSIER_SETTINGS_KEY`, OIDC/S3 secrets, or session/CSRF cookies to a report or
  issue.
- A reproduction must use **synthetic fixtures only**: generated media, synthetic
  identities, and invented hostnames/bucket names (for example `example.test`).
- Remove real credentials, endpoint hostnames and bucket names from anything you
  paste - describe their shape instead.

Ordinary (non-security) bugs go through the bug-report issue template, which enforces
the same synthetic-fixtures-only rule for attachments.

## Known documented posture

The default Compose bind is LAN-direct (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1) and the
optional OIDC authentication gate is **disabled by default**, so the default deployment is
unauthenticated on a trusted LAN by design; the documented loopback hardening is
`API_BIND_HOST=127.0.0.1`. Enable OIDC before exposing the API beyond a trusted LAN
(see [docs/infra.md](docs/infra.md#authentication-optional-oidc) and
[docs/architecture.md](docs/architecture.md#dd3---optional-oidc-auth-gate-default-off-2026-12-16));
an enabled but incomplete OIDC configuration fails closed (503 `auth_misconfigured` on
protected API routes, WebSockets close 1008 before accept, public paths limited to
health/readiness/auth/setup/static).
When OIDC is enabled, users may also mint scoped `dos_` API tokens (hashed at rest,
required expiry, immediate revocation, session-only management). Bearer auth never falls back
to a cookie, is refused on settings/setup/token-management/OIDC/logout paths, and `/ws/jobs`
stays cookie-only; a read token can read all show data because there are no per-user roles. See
DD4 in [docs/architecture.md](docs/architecture.md#dd4---scoped-api-tokens-and-the-public-apiv1-contract-2026-12-20).
When OIDC is disabled, the remaining gates are the loopback-only setup-token wizard, the
trusted-`Host` allowlist, and per-session editor capability tokens; see
[docs/infra.md](docs/infra.md#published-bind-dd1). This also means settings are editable
by anyone who can reach the app in the default posture (DD1), exactly like the rest of the
application; enable OIDC before exposing the API to untrusted clients, which protects
`/api/settings` too. Those default postures are documented design decisions, not by
themselves new findings. Reports that demonstrate bypassing the
remaining gates, the enabled OIDC gate (state/nonce/PKCE validation, id_token signature or
claim checks, allowed-groups enforcement, session/CSRF enforcement, cookie flags), or
exposure beyond a trusted LAN are welcome through the private channel above; the reporting
path is unchanged.

## Supported versions

This repository has **no tagged releases** (`git tag` is empty) and
[CHANGELOG.md](CHANGELOG.md) has only an `[Unreleased]` section, so there is no
supported release line to name. Report against the current `main` / Unreleased state
and include the commit SHA. If releases are cut later, this section should be updated
to list which versions receive security fixes.

## Scope notes

- InsightFace/ArcFace pretrained weights are non-commercial and are never shipped by
  Dossier; see [docs/data-governance.md](docs/data-governance.md) and
  [docs/models.md](docs/models.md#license-audit).
- Encryption at rest and who may reach the host are the operator's responsibility;
  see the Encryption and access section of
  [docs/data-governance.md](docs/data-governance.md#encryption-and-access).
- Optional OIDC auth (when enabled) stores users/sessions in Postgres and keeps the
  state-cookie HMAC key (`oidc_state.key`) on the config volume; OIDC settings are
  UI-owned and persisted in Postgres with the client secret encrypted under
  `DOSSIER_SETTINGS_KEY` (the legacy `settings.json` is an import-only archive).
- API tokens are stored only as SHA-256 digests (with a unique index) and always expire;
  the plaintext is revealed once at creation. Token hashes are part of Postgres backups -
  protect them like the database itself - and are never logged.
