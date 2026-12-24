# Dossier training (separate environment)

`training/` is the separate PyTorch/pip training environment for Dossier
(`training/pyproject.toml`). It is never imported by `app/`; the train image
supplies `torch`/`torchaudio`, while evaluation needs only `numpy`.

- Full recipe, evaluation CLI, train worker, ASD/voice details and worker
  parameters: [docs/training.md](../docs/training.md).
- Agent commands, layout and conventions: [training/AGENTS.md](AGENTS.md).
- Provenance/licences for vendored components:
  [training/asd/README.md](asd/README.md),
  [training/voice/README.md](voice/README.md),
  [dossier_training/asd/README.md](dossier_training/asd/README.md),
  [dossier_training/voice/README.md](dossier_training/voice/README.md).
- Repo-wide docs index: [docs/README.md](../docs/README.md).
