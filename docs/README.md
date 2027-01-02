# Dossier documentation

Start with the root [README](../README.md) for the quickstart and canonical
artifact map, and [AGENTS.md](../AGENTS.md) for commands, verification gates
and conventions. Longer documentation lives here, organized by topic:

| Document | Topic |
|---|---|
| [architecture.md](architecture.md) | System design, layers, registries, database, queue, frontend, decision records |
| [development.md](development.md) | Deliberate exceptions, toolchain deviations, local verification notes |
| [test-suite-health.md](test-suite-health.md) | ADR 0023 test-suite baseline, ratchets, invariants and contract-surface map |
| [infra.md](infra.md) | Compose topology, deployment entrypoint, configuration, hardening, backup/restore |
| [authentication.md](authentication.md) | Optional OIDC gate, API tokens and the public `/api/v1` contract |
| [storage.md](storage.md) | S3 object-store layout, settings store, workspaces, exports, GC and cutover |
| [models.md](models.md) | Face, speaker, ASD, ASR and embedding models, provenance and licence audit |
| [review.md](review.md) | Identity review page, face clustering and statistics definitions |
| [data-governance.md](data-governance.md) | Data-retention, encryption and access rules |
| [training.md](training.md) | Training environment, evaluation CLI, ASD/voice recipes and worker |
| [status.md](status.md) | Implemented milestone summary |
| [contracts/README.md](../contracts/README.md) | Public OpenAPI v1 contract notes and regeneration |

Ecosystem architecture decisions and the repository-structure convention live
in the ecosystem hub (`docs/decisions/`, ADR 0029), not in this repo.
