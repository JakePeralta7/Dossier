FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755 AS base
WORKDIR /training
# OpenCV (headless) needs libgl/libglib at import time; the clip loader shells
# out to ffmpeg to decode audio at 16 kHz mono.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
# The package must exist before `pip install -e .` resolves the source tree.
# This copies dossier_training/asd/vendor (Light-ASD source, weights, notices).
COPY training/pyproject.toml ./pyproject.toml
COPY training/dossier_training ./dossier_training
RUN pip install --no-cache-dir -e .
COPY training ./
# The Postgres password arrives as a file secret; the entrypoint writes a
# pgpass file and exports PGPASSFILE for psycopg (training code does not use
# app.config).
COPY docker/train-entrypoint.sh /usr/local/bin/train-entrypoint
RUN chmod 0755 /usr/local/bin/train-entrypoint
ENTRYPOINT ["/usr/local/bin/train-entrypoint"]
# The profile-gated Compose service consumes the `train` queue (eval, ASD and
# voice fine-tune). `python -m dossier_training.run` remains the CLI.
CMD ["python", "-m", "dossier_training.worker"]

# Compose dev target. Training dependencies come from training/pyproject.toml;
# M6/M7 can add a dev extra here without changing the runtime image.
FROM base AS dev
# Same user as runtime: a root dev trainer with cap_drop ALL cannot write the
# dossier-owned named volumes (the failure fixed for api/worker).
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/datasets /data/models /data/runs /config \
    && chown -R dossier:dossier /training /data /config
USER dossier

# Default target used by compose.yaml's profile-gated train service.
FROM base AS runtime
# Runtime user. /data directories exist in the image so the named volumes
# inherit dossier ownership on first use.
RUN groupadd --gid 10001 dossier \
    && useradd --uid 10001 --gid dossier --create-home --shell /usr/sbin/nologin dossier \
    && mkdir -p /data/datasets /data/models /data/runs /config \
    && chown -R dossier:dossier /training /data /config
USER dossier
