FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS base
WORKDIR /training
# The package must exist before `pip install -e .` resolves the source tree.
COPY training/pyproject.toml ./pyproject.toml
COPY training/dossier_training ./dossier_training
RUN pip install --no-cache-dir -e .
COPY training ./
# The profile-gated Compose service consumes the `train` queue (eval now,
# fine-tune tasks in M6/M7). `python -m dossier_training.run` remains the
# environment-report/eval CLI.
CMD ["python", "-m", "dossier_training.worker"]

# Compose dev target. Training dependencies come from training/pyproject.toml;
# M6/M7 can add a dev extra here without changing the runtime image.
FROM base AS dev

# Default target used by compose.yaml's profile-gated train service.
FROM base AS runtime
