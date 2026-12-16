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
  templates, or config-volume files (`settings.json`, the S3 key files) to a report
  or issue.
- A reproduction must use **synthetic fixtures only**: generated media, synthetic
  identities, and invented hostnames/bucket names (for example `example.test`).
- Remove real credentials, endpoint hostnames and bucket names from anything you
  paste - describe their shape instead.

Ordinary (non-security) bugs go through the bug-report issue template, which enforces
the same synthetic-fixtures-only rule for attachments.

## Known documented posture

The default Compose bind is LAN-direct (`${API_BIND_HOST:-0.0.0.0}:8000`, DD1) with no
per-user authentication yet; the documented loopback hardening is
`API_BIND_HOST=127.0.0.1`. See
[docs/infra.md](docs/infra.md#published-bind-dd1). That posture is a documented design
decision, not by itself a new finding. Reports that demonstrate bypassing the
remaining gates (the loopback-only setup-token wizard, the trusted-Host allowlist, or
the per-session editor capability tokens), or exposure beyond a trusted LAN, are
welcome through the private channel above.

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
