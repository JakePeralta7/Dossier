FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS base
WORKDIR /training
COPY training/pyproject.toml ./pyproject.toml
RUN pip install --no-cache-dir -e .
COPY training ./
CMD ["python", "-m", "dossier_training.run"]

# Compose dev target. Training dependencies come from training/pyproject.toml;
# M6/M7 can add a dev extra here without changing the runtime image.
FROM base AS dev

# Default target used by compose.yaml's profile-gated train service.
FROM base AS runtime
